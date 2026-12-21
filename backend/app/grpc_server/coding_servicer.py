"""The CodingService RPCs: proto in, coding_layer.service out, failures as status + safe trailers.

Every request carries a CodingCaller whose user_id Java took from a verified
JWT; the service-token interceptor is what makes that trustworthy. Nothing
here logs request bodies (PutCredential carries an API key). Coding calls do
not pass through the pipeline's OperationGate: turns run on the coding
layer's own worker pool and never hold an RPC thread.
"""

import functools

import grpc
from google.protobuf import json_format

from coding_layer.errors import CodingError
from coding_layer.service import CodingService
from config import get_logger
from grpc_server.auth import ERROR_CODE_KEY
from grpc_server.generated import atlas_service_pb2 as pb
from grpc_server.generated import atlas_service_pb2_grpc as pb_grpc

logger = get_logger(__name__)

_STATUS = {name: getattr(grpc.StatusCode, name) for name in (
    "INVALID_ARGUMENT", "NOT_FOUND", "ALREADY_EXISTS", "ABORTED", "FAILED_PRECONDITION", "RESOURCE_EXHAUSTED",
    "UNAVAILABLE", "DEADLINE_EXCEEDED", "UNAUTHENTICATED", "PERMISSION_DENIED", "INTERNAL", "CANCELLED")}
MAX_REQUEST_ID = 128


def _abort(context, status, code: str, message: str, request_id: str = "", retry_after: int | None = None):
    # Plain (non -bin) metadata must be ASCII; the full text is also the status details.
    trailers = [(ERROR_CODE_KEY, code), ("atlas-safe-message", message.encode("ascii", "replace").decode()[:1000])]
    if request_id:
        trailers.append(("atlas-request-id", request_id))
    if retry_after:
        trailers.append(("atlas-retry-after", str(int(retry_after))))
    context.set_trailing_metadata(tuple(trailers))
    context.abort(status, message)


def _caller(request):
    caller = request if isinstance(request, pb.CodingCaller) else request.caller
    return caller.user_id, caller.request_id[:MAX_REQUEST_ID]


def rpc(response_type):
    """Runs one service call; dict results become the response message by field name."""

    def wrap(method):
        @functools.wraps(method)
        def handler(self, request, context):
            user_id, request_id = _caller(request)
            try:
                result = method(self, request, user_id, request_id)
            except CodingError as error:
                _abort(context, _STATUS.get(error.status, grpc.StatusCode.INTERNAL), error.code, error.message,
                       request_id, error.retry_after)
            except Exception as error:
                logger.exception("Coding RPC %s failed (request %s): %s", method.__name__, request_id,
                                 error.__class__.__name__)
                _abort(context, grpc.StatusCode.INTERNAL, "CODING_INTERNAL", "Coding failed unexpectedly.", request_id)
            if isinstance(result, dict):
                return json_format.ParseDict(result, response_type(), ignore_unknown_fields=True)
            return result

        return handler

    return wrap


class CodingServicer(pb_grpc.CodingServiceServicer):
    def __init__(self, service: CodingService) -> None:
        self.service = service

    # ------------------------------------------------------------------ settings

    @rpc(pb.CodingSettings)
    def GetSettings(self, request, user, rid):
        return self.service.get_settings(user)

    @rpc(pb.ListCodingModelsResponse)
    def ListModels(self, request, user, rid):
        return self.service.list_models(user, request.provider)

    @rpc(pb.CodingSettings)
    def SetActiveProfile(self, request, user, rid):
        return self.service.set_active(user, request.provider, request.model_id, request.expected_version)

    @rpc(pb.CredentialStatus)
    def PutCredential(self, request, user, rid):
        return self.service.put_credential(user, request.provider, request.api_key, request.session_only,
                                           request.model_id)

    @rpc(pb.CredentialStatus)
    def DeleteCredential(self, request, user, rid):
        return self.service.delete_credential(user, request.provider)

    @rpc(pb.TestConnectionResponse)
    def TestConnection(self, request, user, rid):
        return self.service.test_connection(user, request.provider, request.model_id)

    # ------------------------------------------------------------------ local model

    @rpc(pb.LocalRecommendation)
    def GetLocalRecommendation(self, request, user, rid):
        return self.service.local_recommendation(user)

    @staticmethod
    def _download(row):
        return {"download_id": row["download_id"], "model_key": row["model_key"], "state": row["state"],
                "bytes_done": row["bytes_done"], "bytes_total": row["bytes_total"], "error_code": row["error_code"],
                "message": row["message"], "started_at": row["started_at"], "finished_at": row["finished_at"] or "",
                "resumed": bool(row["resumed"])}

    @rpc(pb.DownloadStatus)
    def StartDownload(self, request, user, rid):
        return self._download(self.service.start_download(user, request.model_key, request.client_request_id))

    @rpc(pb.DownloadStatus)
    def GetDownload(self, request, user, rid):
        return self._download(self.service.get_download(user, request.download_id))

    @rpc(pb.DownloadStatus)
    def CancelDownload(self, request, user, rid):
        return self._download(self.service.cancel_download(user, request.download_id))

    @rpc(pb.DownloadStatus)
    def RetryDownload(self, request, user, rid):
        return self._download(self.service.retry_download(user, request.download_id))

    # ------------------------------------------------------------------ roots and workspaces

    @rpc(pb.ListRootsResponse)
    def ListRoots(self, request, user, rid):
        return self.service.list_roots(user)

    @rpc(pb.ListRootEntriesResponse)
    def ListRootEntries(self, request, user, rid):
        return self.service.list_root_entries(user, request.root_id, request.path)

    @rpc(pb.ListWorkspacesResponse)
    def ListWorkspaces(self, request, user, rid):
        return self.service.list_workspaces(user, request.limit, request.cursor)

    @rpc(pb.Workspace)
    def CreateWorkspace(self, request, user, rid):
        return self.service.create_workspace(user, request.kind, request.root_id, request.path, request.name,
                                             request.client_request_id)

    @rpc(pb.Workspace)
    def GetWorkspace(self, request, user, rid):
        return self.service.get_workspace(user, request.workspace_id)

    @rpc(pb.Workspace)
    def PromoteWorkspace(self, request, user, rid):
        return self.service.promote_workspace(user, request.workspace_id, request.root_id, request.path, request.name,
                                              request.expected_revision)

    @rpc(pb.Workspace)
    def RefreshWorkspace(self, request, user, rid):
        return self.service.refresh_workspace(user, request.workspace_id)

    @rpc(pb.Workspace)
    def CloseWorkspace(self, request, user, rid):
        return self.service.close_workspace(user, request.workspace_id)

    @rpc(pb.ExportResponse)
    def ExportWorkspace(self, request, user, rid):
        found = self.service.export_workspace(user, request.workspace_id)
        return pb.ExportResponse(filename=found["filename"], data=found["data"], files=found["files"],
                                 skipped=found["skipped"])

    @rpc(pb.Workspace)
    def SetConsent(self, request, user, rid):
        return self.service.set_consent(user, request.workspace_id, request.provider, request.granted)

    # ------------------------------------------------------------------ files

    @rpc(pb.GetTreeResponse)
    def GetTree(self, request, user, rid):
        return self.service.get_tree(user, request.workspace_id, request.path, request.cursor, request.limit)

    @rpc(pb.FileContent)
    def GetFile(self, request, user, rid):
        return self.service.get_file(user, request.workspace_id, request.path, request.session_id, request.changeset_id)

    @rpc(pb.SearchFilesResponse)
    def SearchFiles(self, request, user, rid):
        return self.service.search_files(user, request.workspace_id, request.query, request.limit)

    # ------------------------------------------------------------------ sessions

    @rpc(pb.ListSessionsResponse)
    def ListSessions(self, request, user, rid):
        return self.service.list_sessions(user, request.workspace_id, request.limit, request.cursor)

    @rpc(pb.CodingSession)
    def CreateSession(self, request, user, rid):
        return self.service.create_session(user, request.workspace_id, request.title, request.client_request_id)

    @rpc(pb.CodingSession)
    def GetSession(self, request, user, rid):
        return self.service.get_session(user, request.session_id)

    @rpc(pb.ListHistoryResponse)
    def ListHistory(self, request, user, rid):
        return self.service.list_history(user, request.session_id, request.limit, request.cursor)

    @rpc(pb.SnapshotRecord)
    def CreateSnapshot(self, request, user, rid):
        return self.service.create_snapshot(user, request.session_id, request.label)

    # ------------------------------------------------------------------ runs

    @rpc(pb.RunStatus)
    def SubmitTurn(self, request, user, rid):
        return self.service.submit_turn(user, request.session_id, request.client_request_id, request.task,
                                        list(request.attachment_refs), request.expected_workspace_revision,
                                        request.expected_profile_version, rid)

    @rpc(pb.RunStatus)
    def GetRun(self, request, user, rid):
        return self.service.get_run(user, request.run_id)

    @rpc(pb.ListRunEventsResponse)
    def ListRunEvents(self, request, user, rid):
        return self.service.list_run_events(user, request.run_id, request.after_sequence, request.limit)

    @rpc(pb.RunStatus)
    def CancelRun(self, request, user, rid):
        return self.service.cancel_run(user, request.run_id)

    # ------------------------------------------------------------------ changesets

    @rpc(pb.Changeset)
    def GetChangeset(self, request, user, rid):
        return self.service.get_changeset(user, request.changeset_id)

    @rpc(pb.Changeset)
    def ApplyChangeset(self, request, user, rid):
        return self.service.apply_changeset(user, request.changeset_id, request.revision)

    @rpc(pb.Changeset)
    def DiscardChangeset(self, request, user, rid):
        return self.service.discard_changeset(user, request.changeset_id, request.revision)

    @rpc(pb.Changeset)
    def UndoChangeset(self, request, user, rid):
        return self.service.undo_changeset(user, request.changeset_id, request.revision)
