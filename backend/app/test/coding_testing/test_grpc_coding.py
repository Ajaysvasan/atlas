"""CodingService over a real loopback gRPC server: token check, status codes, trailers, isolation."""

import logging
import time

import grpc
import pytest

from coding_layer.service import CodingService
from grpc_server.coding_servicer import CodingServicer
from grpc_server.generated import atlas_service_pb2 as pb
from grpc_server.generated import atlas_service_pb2_grpc as pb_grpc
from grpc_server.server import build_server
from grpc_server.settings import GrpcSettings

from .conftest import ALICE, BOB, FAKE_KEY, switch

TOKEN = "coding-test-token-0123456789abcdef"


@pytest.fixture
def rpc(settings, projects, monkeypatch):
    monkeypatch.setenv("ATLAS_GRPC_SERVICE_TOKEN", TOKEN)
    grpc_settings = GrpcSettings.from_environment()
    service = CodingService(settings)
    service.workspaces.grant_root(ALICE, projects)
    server, port = build_server(pb_grpc.AtlasServiceServicer(), grpc_settings, port=0, coding=CodingServicer(service))
    server.start()
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    stub = pb_grpc.CodingServiceStub(channel)
    yield stub, service
    channel.close()
    server.stop(None)
    service.close()


def meta(token=TOKEN):
    return (("authorization", f"Bearer {token}"),)


def caller(user=ALICE):
    return pb.CodingCaller(request_id="req-test-1", user_id=user)


def trailers(error):
    return dict(error.trailing_metadata() or ())


def test_calls_without_the_service_token_are_refused(rpc):
    stub, _ = rpc
    with pytest.raises(grpc.RpcError) as caught:
        stub.GetSettings(caller(), metadata=meta("wrong"))
    assert caught.value.code() == grpc.StatusCode.UNAUTHENTICATED
    with pytest.raises(grpc.RpcError):
        stub.GetSettings(caller())


def test_settings_roundtrip_and_credential_is_write_only(rpc, caplog):
    stub, _ = rpc
    caplog.set_level(logging.DEBUG)
    settings = stub.GetSettings(caller(), metadata=meta())
    assert settings.user_id == ALICE and {p.provider for p in settings.providers} >= {"local", "anthropic", "scripted"}
    status = stub.PutCredential(pb.PutCredentialRequest(caller=caller(), provider="anthropic", api_key=FAKE_KEY),
                                metadata=meta())
    assert status.credential_state == "saved"
    again = stub.GetSettings(caller(), metadata=meta())
    assert FAKE_KEY not in str(again) and FAKE_KEY not in caplog.text
    assert next(p for p in again.providers if p.provider == "anthropic").credential_state == "saved"


def test_full_turn_over_grpc(rpc):
    stub, _ = rpc
    roots = stub.ListRoots(caller(), metadata=meta())
    assert "coding_grant_root.py" in roots.grant_command and ALICE in roots.grant_command
    workspace = stub.CreateWorkspace(pb.CreateWorkspaceRequest(caller=caller(), kind="existing",
                                                               root_id=roots.roots[0].root_id, path="demo"),
                                     metadata=meta())
    stub.SetActiveProfile(pb.SetActiveProfileRequest(caller=caller(), provider="scripted", model_id="scripted-v1"),
                          metadata=meta())
    session = stub.CreateSession(pb.CreateSessionRequest(caller=caller(), workspace_id=workspace.workspace_id,
                                                         title="t"), metadata=meta())
    run = stub.SubmitTurn(pb.SubmitTurnRequest(caller=caller(), session_id=session.session_id,
                                               client_request_id="grpc-turn-0001",
                                               task='replace "a - b" with "a + b" in src/calc.py'), metadata=meta())
    assert run.status == "QUEUED"
    after, events = 0, []
    for _ in range(300):
        page = stub.ListRunEvents(pb.ListRunEventsRequest(caller=caller(), run_id=run.run_id, after_sequence=after),
                                  metadata=meta())
        events += list(page.events)
        after = events[-1].sequence if events else after
        if page.terminal:
            break
        time.sleep(0.02)
    assert page.run.status == "PROPOSED" and events[-1].terminal
    changeset = stub.GetChangeset(pb.ChangesetRequest(caller=caller(), changeset_id=page.run.changeset_id),
                                  metadata=meta())
    assert changeset.executed is False and "+    return a + b" in changeset.files[0].diff
    applied = stub.ApplyChangeset(pb.ChangesetActionRequest(caller=caller(), changeset_id=changeset.changeset_id,
                                                            revision=changeset.revision), metadata=meta())
    assert applied.state == "applied" and applied.can_undo
    exported = stub.ExportWorkspace(pb.WorkspaceRequest(caller=caller(), workspace_id=workspace.workspace_id),
                                    metadata=meta())
    assert exported.data[:2] == b"PK" and exported.files >= 2


def test_not_found_is_identical_for_foreign_and_unknown(rpc):
    stub, service = rpc
    workspace = service.create_workspace(ALICE, "standalone", "", "", "mine", "")
    errors = []
    for user, workspace_id in ((BOB, workspace["workspace_id"]), (ALICE, "00000000-0000-4000-8000-000000000000")):
        with pytest.raises(grpc.RpcError) as caught:
            stub.GetWorkspace(pb.WorkspaceRequest(caller=caller(user), workspace_id=workspace_id), metadata=meta())
        errors.append((caught.value.code(), caught.value.details(), trailers(caught.value)["atlas-error-code"]))
    assert errors[0] == errors[1] == (grpc.StatusCode.NOT_FOUND, "No such workspace.", "CODING_NOT_FOUND")


def test_errors_carry_safe_trailers(rpc):
    stub, _ = rpc
    with pytest.raises(grpc.RpcError) as caught:
        stub.SubmitTurn(pb.SubmitTurnRequest(caller=caller(), session_id="x", client_request_id="bad"), metadata=meta())
    assert caught.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    found = trailers(caught.value)
    assert found["atlas-error-code"] == "CODING_INVALID" and found["atlas-request-id"] == "req-test-1"
    with pytest.raises(grpc.RpcError) as caught:
        stub.ListSessions(pb.ListSessionsRequest(caller=caller(), cursor="%%%"), metadata=meta())
    assert trailers(caught.value)["atlas-error-code"] == "INVALID_CURSOR"
    with pytest.raises(grpc.RpcError) as caught:
        stub.GetSettings(pb.CodingCaller(request_id="r"), metadata=meta())
    assert caught.value.code() == grpc.StatusCode.UNAUTHENTICATED


def test_busy_carries_retry_after(rpc):
    stub, service = rpc
    workspace = service.create_workspace(ALICE, "standalone", "", "", "w", "")
    switch(service, ALICE, "scripted", "scripted-v1")
    session = service.create_session(ALICE, workspace["workspace_id"], "s", "")
    stub.SubmitTurn(pb.SubmitTurnRequest(caller=caller(), session_id=session["session_id"],
                                         client_request_id="slow-turn-001", task="slow 5"), metadata=meta())
    with pytest.raises(grpc.RpcError) as caught:
        stub.SubmitTurn(pb.SubmitTurnRequest(caller=caller(), session_id=session["session_id"],
                                             client_request_id="slow-turn-002", task="again"), metadata=meta())
    assert caught.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
    assert trailers(caught.value)["atlas-retry-after"] == "5"


def test_unexpected_errors_do_not_leak(rpc, monkeypatch):
    stub, service = rpc

    def broken(user_id):
        raise RuntimeError("/home/secret/path exploded with sk-live-123")

    monkeypatch.setattr(service, "get_settings", broken)
    with pytest.raises(grpc.RpcError) as caught:
        stub.GetSettings(caller(), metadata=meta())
    assert caught.value.code() == grpc.StatusCode.INTERNAL
    assert "/home" not in caught.value.details() and "sk-live" not in caught.value.details()
