"""The coding service end to end with the scripted provider: ownership, idempotency, runs, memory, recovery."""

import json
import logging
import os
import time
from types import SimpleNamespace

import pytest

from coding_layer.errors import Busy, ConsentRequired, Invalid, NotFound, SetupRequired, Stale
from coding_layer.service import CodingService

from .conftest import ALICE, BOB, FAKE_KEY, client_id, open_demo, wait_run, switch

FIX = 'Please fix: replace "a - b" with "a + b" in src/calc.py'


def ready(service, projects, user=ALICE):
    workspace = open_demo(service, projects, user)
    switch(service, user, "scripted", "scripted-v1")
    session = service.create_session(user, workspace["workspace_id"], "Fix add", "")
    return workspace, session


def submit(service, session, task=FIX, user=ALICE, **kw):
    return service.submit_turn(user, session["session_id"], kw.pop("rid", client_id()), task, kw.pop("attachments", []),
                               kw.pop("revision", 0), kw.pop("version", 0), "corr-1")


def test_proposal_apply_undo_flow_and_memory(service, projects):
    workspace, session = ready(service, projects)
    run = wait_run(service, ALICE, submit(service, session)["run_id"])
    assert run["status"] == "PROPOSED" and run["changeset_id"]
    events = service.list_run_events(ALICE, run["run_id"], 0, 100)
    assert events["terminal"] and [e["sequence"] for e in events["events"]] == list(range(1, len(events["events"]) + 1))
    assert events["events"][-1]["type"] == "proposal" and "not executed" in events["events"][-1]["text"]
    changeset = service.get_changeset(ALICE, run["changeset_id"])
    assert changeset["executed"] is False and changeset["state"] == "pending"
    assert "a - b" in (projects / "demo" / "src" / "calc.py").read_text()
    pending = service.get_file(ALICE, workspace["workspace_id"], "src/calc.py", session["session_id"], "")
    assert pending["pending"] and "a + b" in pending["content"]
    applied = service.apply_changeset(ALICE, run["changeset_id"], changeset["revision"])
    assert applied["state"] == "applied" and applied["can_undo"]
    history = service.list_history(ALICE, session["session_id"], 0, "")["items"]
    assert history[0]["status"] == "applied" and history[0]["changeset_id"] == run["changeset_id"]
    current = service.get_session(ALICE, session["session_id"])["current_work"]
    assert "Applied" in current and "Not executed" in current
    state = projects / "demo" / ".atlas_coding" / "sessions" / session["session_id"]
    changes = json.loads((state / "changes.json").read_text())
    assert changes[0]["status"] == "applied" and changes[0]["files"][0]["path"] == "src/calc.py"
    assert list((state / "snapshots").glob("*.md"))
    undone = service.undo_changeset(ALICE, run["changeset_id"], changeset["revision"])
    assert undone["state"] == "undone" and "a - b" in (projects / "demo" / "src" / "calc.py").read_text()


def test_another_users_resources_look_missing(service, projects):
    workspace, session = ready(service, projects)
    run = wait_run(service, ALICE, submit(service, session)["run_id"])
    calls = [
        lambda: service.get_workspace(BOB, workspace["workspace_id"]),
        lambda: service.get_session(BOB, session["session_id"]),
        lambda: service.list_history(BOB, session["session_id"], 0, ""),
        lambda: service.get_run(BOB, run["run_id"]),
        lambda: service.list_run_events(BOB, run["run_id"], 0, 10),
        lambda: service.cancel_run(BOB, run["run_id"]),
        lambda: service.get_changeset(BOB, run["changeset_id"]),
        lambda: service.apply_changeset(BOB, run["changeset_id"], 1),
        lambda: service.get_file(BOB, workspace["workspace_id"], "src/calc.py", "", ""),
        lambda: service.get_tree(BOB, workspace["workspace_id"], "", "", 0),
        lambda: service.create_session(BOB, workspace["workspace_id"], "x", ""),
        lambda: service.export_workspace(BOB, workspace["workspace_id"]),
    ]
    for call in calls:
        with pytest.raises(NotFound):
            call()
    assert service.list_workspaces(BOB, 0, "")["workspaces"] == []
    # Unknown ids get exactly the same answer.
    with pytest.raises(NotFound) as unknown:
        service.get_run(ALICE, "00000000-0000-4000-8000-000000000000")
    with pytest.raises(NotFound) as foreign:
        service.get_run(BOB, run["run_id"])
    assert unknown.value.message == foreign.value.message and unknown.value.code == foreign.value.code


def test_idempotent_submission(service, projects):
    _, session = ready(service, projects)
    first = submit(service, session, rid="same-request-1")
    wait_run(service, ALICE, first["run_id"])
    again = submit(service, session, rid="same-request-1")
    assert again["run_id"] == first["run_id"] and again["deduplicated"]
    with pytest.raises(Invalid) as caught:
        submit(service, session, task="something else", rid="same-request-1")
    assert caught.value.code == "IDEMPOTENCY_MISMATCH"


def test_one_active_turn_per_session_and_cancel(service, projects):
    _, session = ready(service, projects)
    slow = submit(service, session, task="slow 10")
    with pytest.raises(Busy):
        submit(service, session, task="another")
    service.cancel_run(ALICE, slow["run_id"])
    run = wait_run(service, ALICE, slow["run_id"])
    assert run["status"] == "CANCELLED" and run["cancel_requested"]
    assert service.list_history(ALICE, session["session_id"], 0, "")["items"][-1]["status"] == "cancelled"


def test_stale_profile_and_workspace_revision(service, projects):
    workspace, session = ready(service, projects)
    with pytest.raises(Stale) as caught:
        submit(service, session, version=99)
    assert caught.value.code == "PROFILE_CHANGED"
    with pytest.raises(Stale):
        submit(service, session, revision=workspace["revision"] + 5)


def test_setup_and_consent_are_required_for_hosted(service, projects):
    workspace, session = ready(service, projects)
    switch(service, ALICE, "anthropic", "claude-opus-5-5")
    with pytest.raises(SetupRequired) as caught:
        submit(service, session)
    assert caught.value.code == "CREDENTIAL_REQUIRED"
    service.put_credential(ALICE, "anthropic", FAKE_KEY, False)
    with pytest.raises(ConsentRequired):
        submit(service, session)
    switch(service, ALICE, "local", "qwen2.5-coder-3b-instruct-q4_k_m")
    with pytest.raises(SetupRequired) as caught:
        submit(service, session)
    assert caught.value.code == "MODEL_NOT_INSTALLED"


def test_hosted_turn_with_fake_client_and_revocation(settings, projects, fake_clients):
    service = CodingService(settings, client_factory=fake_clients.factory)
    try:
        workspace, session = ready(service, projects)
        service.put_credential(ALICE, "anthropic", FAKE_KEY, False)
        service.set_consent(ALICE, workspace["workspace_id"], "anthropic", True)
        switch(service, ALICE, "anthropic", "claude-opus-5-5")
        fake_clients.responses = [SimpleNamespace(content=[SimpleNamespace(type="text", text="It subtracts.")],
                                                  stop_reason="end_turn", model="claude-opus-5-5",
                                                  usage=SimpleNamespace(input_tokens=10, output_tokens=5))]
        run = wait_run(service, ALICE, submit(service, session, task="What does add do?",
                                              attachments=["src/calc.py"])["run_id"])
        assert run["status"] == "COMPLETED"
        sent = fake_clients.requests[0][1]
        assert "return a - b" in sent["messages"][0]["content"]          # the attached file
        assert "SECRET=" not in json.dumps(sent, default=str)            # .env never leaves
        assert fake_clients.keys[-1] == FAKE_KEY
        # Withdrawing consent stops new turns.
        service.set_consent(ALICE, workspace["workspace_id"], "anthropic", False)
        with pytest.raises(ConsentRequired):
            submit(service, session)
    finally:
        service.close()


def test_replacing_a_key_stops_running_turns(settings, projects, fake_clients):
    import threading

    gate = threading.Event()
    service = CodingService(settings, client_factory=fake_clients.factory)
    try:
        workspace, session = ready(service, projects)
        service.put_credential(ALICE, "openai", FAKE_KEY, False)
        service.set_consent(ALICE, workspace["workspace_id"], "openai", True)
        switch(service, ALICE, "openai", "gpt-5")

        def blocked(**request):
            gate.wait(5)
            raise ConnectionError("closed")

        original = fake_clients.factory

        def factory(provider, key, timeout=300.0):
            client = original(provider, key, timeout)
            client.chat.completions.create = blocked
            client.close = gate.set
            return client

        service.client_factory = factory
        run = submit(service, session, task="Explain")
        time.sleep(0.3)
        result = service.put_credential(ALICE, "openai", FAKE_KEY + "x", False)
        assert result["runs_stopped"] == 1
        final = wait_run(service, ALICE, run["run_id"])
        assert final["status"] == "CANCELLED" and final["error_code"] == "CREDENTIAL_REVOKED"
    finally:
        service.close()


def test_credentials_are_never_returned_or_logged(service, caplog):
    caplog.set_level(logging.DEBUG)
    status = service.put_credential(ALICE, "anthropic", FAKE_KEY, False)
    assert status == {"provider": "anthropic", "credential_state": "saved", "session_expires_at": "", "runs_stopped": 0}
    settings_view = service.get_settings(ALICE)
    blob = json.dumps(settings_view)
    assert FAKE_KEY not in blob and FAKE_KEY not in caplog.text
    row = service.store.one("SELECT sealed FROM coding_credentials WHERE user_id = ?", (ALICE,))
    assert FAKE_KEY.encode() not in row["sealed"]
    assert service.delete_credential(ALICE, "anthropic")["credential_state"] == "none"
    with pytest.raises(Invalid):
        service.put_credential(ALICE, "anthropic", "short", False)
    with pytest.raises(Invalid):
        service.put_credential(ALICE, "anthropic", "has spaces in it 1234567890", False)


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits: Windows cannot make the key file group-readable")
def test_session_only_fallback_when_storage_is_insecure(settings, tmp_path):
    key_file = tmp_path / "loose.key"
    key_file.write_bytes(os.urandom(32))
    key_file.chmod(0o644)
    from dataclasses import replace

    service = CodingService(replace(settings, key_file=key_file))
    try:
        assert not service.get_settings(ALICE)["secure_storage"]
        status = service.put_credential(ALICE, "gemini", FAKE_KEY, False)
        assert status["credential_state"] == "session" and status["session_expires_at"]
        assert service.store.one("SELECT COUNT(*) AS n FROM coding_credentials")["n"] == 0
    finally:
        service.close()


def test_profile_versions_and_switching(service):
    first = switch(service, ALICE, "scripted", "scripted-v1")["active"]
    second = service.set_active(ALICE, "local", "qwen2.5-coder-3b-instruct-q4_k_m", first["version"])["active"]
    assert second["version"] == first["version"] + 1 and not second["ready"]
    with pytest.raises(Stale):
        service.set_active(ALICE, "scripted", "scripted-v1", first["version"])
    with pytest.raises(Stale):  # 0 is not "unchecked": it matches only an account that never chose a model
        service.set_active(ALICE, "scripted", "scripted-v1", 0)
    with pytest.raises(Invalid):
        switch(service, ALICE, "local", "not-in-manifest")


def test_code_segments_are_stored_as_artifacts(service, projects):
    from coding_layer import actions as A
    from coding_layer.providers.base import Step

    _, session = ready(service, projects)
    service.scripted.steps = [Step([A.Final([A.Segment("prose", "Here:"), A.Segment("code", "print(1)", "python")])])]
    run = wait_run(service, ALICE, submit(service, session, task="show me")["run_id"])
    assert run["status"] == "COMPLETED"
    item = service.list_history(ALICE, session["session_id"], 0, "")["items"][-1]
    assert item["response"] == "Here:" and item["segments"][1] == {"kind": "code", "artifact_id": item["segments"][1]["artifact_id"],
                                                                   "language": "python", "code": "print(1)"}


def test_recovery_marks_unfinished_runs_interrupted(service, projects):
    _, session = ready(service, projects)
    run = wait_run(service, ALICE, submit(service, session)["run_id"])
    service.store.execute("UPDATE coding_runs SET status = 'GENERATING' WHERE run_id = ?", (run["run_id"],))
    assert service.recover()["runs"] == 1
    assert service.get_run(ALICE, run["run_id"])["status"] == "INTERRUPTED"


def test_event_cursor_expiry(settings, projects):
    from dataclasses import replace

    service = CodingService(replace(settings, event_retention=3))
    try:
        _, session = ready(service, projects)
        run = wait_run(service, ALICE, submit(service, session)["run_id"])
        page = service.list_run_events(ALICE, run["run_id"], 1, 50)
        assert page["cursor_expired"] and page["events"][-1]["terminal"]
    finally:
        service.close()


def test_pagination_and_bad_cursors(service, projects):
    workspace = open_demo(service, projects)
    for i in range(5):
        service.create_session(ALICE, workspace["workspace_id"], f"s{i}", "")
    first = service.list_sessions(ALICE, workspace["workspace_id"], 2, "")
    second = service.list_sessions(ALICE, workspace["workspace_id"], 2, first["next_cursor"])
    assert len(first["sessions"]) == 2 and len(second["sessions"]) == 2
    assert not {s["session_id"] for s in first["sessions"]} & {s["session_id"] for s in second["sessions"]}
    with pytest.raises(Invalid) as caught:
        service.list_sessions(ALICE, "", 2, "not-a-cursor!!")
    assert caught.value.code == "INVALID_CURSOR"


def test_files_tree_and_search(service, projects):
    workspace = open_demo(service, projects)
    tree = service.get_tree(ALICE, workspace["workspace_id"], "", "", 0)
    names = {e["name"]: e for e in tree["entries"]}
    assert "src" in names and names[".env"]["excluded"] and "node_modules" not in names and ".atlas_coding" not in names
    with pytest.raises(Invalid):
        service.get_file(ALICE, workspace["workspace_id"], ".env", "", "")
    assert service.search_files(ALICE, workspace["workspace_id"], "def mul", 0)["hits"][0]["path"] == "src/calc.py"


def test_standalone_flow_creates_files_on_apply(service):
    workspace = service.create_workspace(ALICE, "standalone", "", "", "Scratch", "")
    assert workspace["state"] == "virtual"
    switch(service, ALICE, "scripted", "scripted-v1")
    session = service.create_session(ALICE, workspace["workspace_id"], "Scratch", "")
    run = wait_run(service, ALICE, submit(service, session, task='create hello.py with "print(\\"hi\\")\\n"')["run_id"])
    assert run["status"] == "PROPOSED", run
    changeset = service.apply_changeset(ALICE, run["changeset_id"], 1)
    assert changeset["state"] == "applied"
    content = service.get_file(ALICE, workspace["workspace_id"], "hello.py", "", "")["content"]
    assert content == 'print("hi")\n'
    assert service.get_workspace(ALICE, workspace["workspace_id"])["state"] == "materialized"
