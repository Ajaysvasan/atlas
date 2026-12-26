"""CL-01: the coding layer's single entry point: ownership, idempotency, async runs and their events.

Every method takes the caller's user id (from the verified JWT, via Java and
the authenticated gRPC channel) and looks things up by (id, user). Another
account's resource answers exactly like a missing one. Turns run on a small
worker pool; their progress is a sequence of safe events a client polls.
"""

import base64
import json
import os
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

from coding_layer import actions as A
from coding_layer import context as C
from coding_layer import instructions, paths
from coding_layer.changesets import ChangesetManager
from coding_layer.common import is_client_id, is_id, is_user, new_id, now, sha256_bytes, sha256_text
from coding_layer.credentials import CredentialService, ProfileService
from coding_layer.downloads import DownloadManager
from coding_layer.engine import TurnEngine, TurnHooks
from coding_layer.errors import (
    Busy, Cancelled, CodingError, ConsentRequired, Invalid, NotFound, PayloadTooLarge, SetupRequired, Stale,
)
from coding_layer.local_models import LocalModel, load_manifest, recommendation
from coding_layer.memory import SessionMemory
from coding_layer.providers import hosted
from coding_layer.providers.base import HOSTED, LABELS, ModelInfo
from coding_layer.providers.local import LOCAL_PROTOCOL, LocalProvider, LocalRuntime
from coding_layer.providers.scripted import SCRIPTED_MODEL, ScriptedProvider
from coding_layer.repository import RepositoryIndex, language_of, looks_binary
from coding_layer.settings import CodingSettings
from coding_layer.store import CodingStore
from coding_layer.tools import ToolExecutor
from coding_layer.vault import Secret, Vault
from coding_layer.workspaces import WorkspaceManager, WorkspaceView
from config import get_logger

logger = get_logger(__name__)

ACTIVE_RUNS = ("QUEUED", "RETRIEVING", "GENERATING")
TERMINAL_RUNS = ("PROPOSED", "COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED")
MAX_TASK_CHARS = 20_000
MAX_ATTACHMENTS = 8
MAX_DISPLAY_BYTES = 512 * 1024
GRANT_COMMAND = "uv run --no-sync python scripts/coding_grant_root.py --user {user} /path/to/your/projects"


def encode_cursor(*values) -> str:
    return base64.urlsafe_b64encode(json.dumps(list(values)).encode()).decode().rstrip("=")


def decode_cursor(cursor: str, size: int) -> tuple | None:
    if not cursor:
        return None
    try:
        values = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
        if not isinstance(values, list) or len(values) != size or not all(isinstance(v, (str, int)) for v in values):
            raise ValueError
        return tuple(values)
    except (ValueError, TypeError):
        raise Invalid("That page cursor is not valid.", code="INVALID_CURSOR") from None


def page_limit(limit: int, default: int = 50, maximum: int = 200) -> int:
    return default if not limit or limit <= 0 else min(limit, maximum)


@dataclass
class RunHandle:
    run_id: str
    cancel: threading.Event = field(default_factory=threading.Event)
    session: object = None
    reason: str = "cancelled"


class CodingService:
    def __init__(self, settings: CodingSettings, *, store: CodingStore | None = None, vault: Vault | None = None,
                 client_factory=hosted.make_client, local_loader=None, http_factory=None,
                 scripted: ScriptedProvider | None = None) -> None:
        self.settings = settings
        self.store = store or CodingStore(settings.database)
        self.store.migrate()
        self.vault = vault or Vault(settings.key_file, settings.session_key_seconds)
        self.credentials = CredentialService(self.store, self.vault)
        self.profiles = ProfileService(self.store)
        self.workspaces = WorkspaceManager(self.store, settings)
        self.changesets = ChangesetManager(self.store, self.workspaces, settings)
        self.memory = SessionMemory(self.store)
        self.manifest: Dict[str, LocalModel] = load_manifest()
        self.downloads = DownloadManager(self.store, settings, self.manifest,
                                         **({"http_factory": http_factory} if http_factory else {}))
        self.runtime = LocalRuntime(self.downloads, settings.local_idle_seconds,
                                    **({"loader": local_loader} if local_loader else {}))
        self.client_factory = client_factory
        self.scripted = scripted or ScriptedProvider()
        self.engine = TurnEngine(settings)
        self.pool = ThreadPoolExecutor(max_workers=settings.workers, thread_name_prefix="coding-turn")
        self.__handles: Dict[str, RunHandle] = {}
        self.__handles_lock = threading.Lock()
        self.__model_info: Dict[Tuple[str, str], ModelInfo] = {}
        self.__submit_lock = threading.Lock()

    # ================================================================== lifecycle

    def recover(self) -> Dict[str, int]:
        """After a restart: unfinished runs become INTERRUPTED; promotions, writes and downloads are reconciled."""
        stamp = now()
        interrupted = 0
        for run in self.store.all(f"SELECT * FROM coding_runs WHERE status IN {ACTIVE_RUNS}"):
            self._finish_run(run, "INTERRUPTED", "INTERRUPTED", "Atlas restarted while this turn was running.",
                             history_status="interrupted")
            interrupted += 1
        promotions = len(self.workspaces.recover())
        writes = len(self.changesets.recover())
        downloads = self.downloads.recover()
        logger.info("Coding recovery at %s: %s runs interrupted, %s promotions, %s journals, %s downloads",
                    stamp, interrupted, promotions, writes, downloads)
        return {"runs": interrupted, "promotions": promotions, "journals": writes, "downloads": downloads}

    def close(self) -> None:
        with self.__handles_lock:
            handles = list(self.__handles.values())
        for handle in handles:
            handle.cancel.set()
            self._abort(handle)
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.runtime.release()
        self.store.close()

    @staticmethod
    def _user(user_id: str) -> str:
        if not is_user(user_id):
            raise Invalid("Missing caller identity.", code="UNAUTHENTICATED", status="UNAUTHENTICATED")
        return user_id

    # ================================================================== settings and models

    def provider_profiles(self, user_id: str) -> List[Dict]:
        remembered = self.profiles.remembered(user_id)
        profiles = []
        model = self.manifest[next(iter(self.manifest))]
        local = self.runtime.status(model)
        state = {"missing": "absent", "downloaded": "installed"}.get(local["state"], local["state"])
        if state == "absent":
            latest = self.downloads.latest(user_id, model.key)
            if latest and latest["state"] in ("queued", "downloading", "verifying"):
                state, local["message"] = "absent", "Downloading"
            elif (self.settings.models_dir / f"{model.file}.part").exists():
                state, local["message"] = "partial", "Partly downloaded; resume from settings."
        profiles.append({"provider": "local", "display_name": LABELS["local"], "credential_state": "not_needed",
                         "model_id": remembered.get("local", model.key), "ready": state in ("installed", "ready"),
                         "state": state, "detail": local["message"]})
        for provider in HOSTED:
            status = self.credentials.status(user_id, provider)
            credential = status["storage"] if status["storage"] != "encrypted" else "saved"
            if status["storage"] == "encrypted" and status["verified_at"] and not status["last_error"]:
                credential = "verified"
            enabled = self.settings.hosted_enabled and provider in self.settings.allowed_hosted
            profiles.append({
                "provider": provider, "display_name": LABELS[provider], "credential_state": credential if enabled else "unavailable",
                "model_id": remembered.get(provider, hosted.DEFAULT_MODELS[provider]),
                "last_verified_at": status["verified_at"], "last_error_code": status["last_error"],
                "ready": enabled and status["configured"], "state": "ready" if enabled and status["configured"] else "setup",
                "detail": "" if enabled else "Hosted providers are disabled on this Atlas.",
                "session_expires_at": status["expires_at"]})
        if self.settings.test_provider:
            profiles.append({"provider": "scripted", "display_name": LABELS["scripted"], "credential_state": "not_needed",
                             "model_id": SCRIPTED_MODEL, "ready": True, "state": "ready",
                             "detail": "Deterministic offline test provider; not a language model."})
        return profiles

    def get_settings(self, user_id: str) -> Dict:
        user_id = self._user(user_id)
        profiles = self.provider_profiles(user_id)
        active = self.profiles.get(user_id)
        ready = next((p["ready"] for p in profiles if p["provider"] == active["provider"]), False)
        label = ""
        if active["provider"]:
            label = f"{LABELS.get(active['provider'], active['provider'])} · {active['model_id']}"
        return {"active": {"provider": active["provider"], "model_id": active["model_id"], "version": active["version"],
                           "ready": bool(active["provider"]) and ready, "label": label},
                "providers": profiles, "secure_storage": self.vault.secure,
                "storage_description": self.vault.description, "user_id": user_id,
                "hosted_enabled": self.settings.hosted_enabled}

    def list_models(self, user_id: str, provider: str) -> Dict:
        user_id = self._user(user_id)
        if provider == "local":
            default = next(iter(self.manifest))
            return {"provider": provider, "note": "Reviewed local models; downloaded only when you ask.",
                    "models": [{"model_id": m.key, "display_name": m.display_name, "context_tokens": m.context_tokens,
                                "output_tokens": m.max_output_tokens, "recommended": m.key == default}
                               for m in self.manifest.values()]}
        if provider == "scripted" and self.settings.test_provider:
            return {"provider": provider, "note": "Offline test provider.",
                    "models": [{"model_id": m.model_id, "display_name": m.label, "context_tokens": m.context_tokens,
                                "output_tokens": m.output_tokens, "recommended": True} for m in ScriptedProvider.models()]}
        self._hosted_allowed(provider)
        key, _reference = self.credentials.open(user_id, provider)
        found = hosted.list_models(provider, key.reveal(), self.client_factory)
        for model in found:
            self.__model_info[(provider, model.model_id)] = model
        return {"provider": provider, "note": "Listed with the provider's free models endpoint.",
                "models": [{"model_id": m.model_id, "display_name": m.label, "context_tokens": m.context_tokens,
                            "output_tokens": m.output_tokens, "recommended": m.model_id == hosted.DEFAULT_MODELS[provider]}
                           for m in found]}

    def _hosted_allowed(self, provider: str) -> None:
        if provider not in HOSTED:
            raise Invalid("Unknown provider.")
        if not self.settings.hosted_enabled or provider not in self.settings.allowed_hosted:
            raise SetupRequired("Hosted providers are disabled on this Atlas.", code="PROVIDER_DISABLED")

    def set_active(self, user_id: str, provider: str, model_id: str, expected_version: int) -> Dict:
        user_id = self._user(user_id)
        if provider == "local":
            if model_id not in self.manifest:
                raise Invalid("That local model is not in the reviewed list.")
        elif provider == "scripted":
            if not self.settings.test_provider:
                raise Invalid("Unknown provider.")
        else:
            self._hosted_allowed(provider)
        # Always compared: 0 matches only an account that has never chosen a model, so a stale tab cannot switch.
        self.profiles.set(user_id, provider, model_id, int(expected_version))
        return self.get_settings(user_id)

    def put_credential(self, user_id: str, provider: str, api_key: str, session_only: bool, model_id: str = "") -> Dict:
        user_id = self._user(user_id)
        self._hosted_allowed(provider)
        status = self.credentials.put(user_id, provider, Secret(api_key or ""), persist=not session_only)
        stopped = self._stop_runs_using(user_id, provider)
        if model_id:
            self.store.execute("INSERT OR REPLACE INTO coding_provider_models (user_id, provider, model_id) VALUES (?,?,?)",
                               (user_id, provider, model_id[:200]))
        return self._credential_view(status, stopped)

    def delete_credential(self, user_id: str, provider: str) -> Dict:
        user_id = self._user(user_id)
        status = self.credentials.delete(user_id, provider)
        return self._credential_view(status, self._stop_runs_using(user_id, provider))

    @staticmethod
    def _credential_view(status: Dict, stopped: int) -> Dict:
        state = {"encrypted": "saved"}.get(status["storage"], status["storage"])
        return {"provider": status["provider"], "credential_state": state, "session_expires_at": status["expires_at"],
                "runs_stopped": stopped}

    def _stop_runs_using(self, user_id: str, provider: str) -> int:
        runs = self.store.all(f"SELECT run_id FROM coding_runs WHERE user_id = ? AND provider = ? AND status IN {ACTIVE_RUNS}",
                              (user_id, provider))
        for run in runs:
            self._request_cancel(run["run_id"], "revoked")
        return len(runs)

    def test_connection(self, user_id: str, provider: str, model_id: str) -> Dict:
        user_id = self._user(user_id)
        if provider == "local":
            model = self.manifest.get(model_id or next(iter(self.manifest)))
            if model is None:
                raise Invalid("Unknown local model.")
            installed = self.downloads.installed(model)
            return {"ok": installed, "category": "ok" if installed else "model",
                    "message": "Downloaded and verified." if installed else "The local model is not downloaded yet.",
                    "billable": False, "context_tokens": model.context_tokens, "output_tokens": model.max_output_tokens}
        if provider == "scripted" and self.settings.test_provider:
            return {"ok": True, "category": "ok", "message": "Offline test provider.", "billable": False,
                    "context_tokens": 32000, "output_tokens": 2048}
        self._hosted_allowed(provider)
        key, _ = self.credentials.open(user_id, provider)
        model_id = model_id or self.profiles.remembered(user_id).get(provider) or hosted.DEFAULT_MODELS[provider]
        try:
            info = hosted.describe_model(provider, key.reveal(), model_id, self.client_factory)
        except CodingError as error:
            category = getattr(error, "category", "provider")
            self.credentials.record_check(user_id, provider, error.code)
            return {"ok": False, "category": category, "message": error.message, "billable": False,
                    "context_tokens": 0, "output_tokens": 0}
        self.__model_info[(provider, model_id)] = info
        self.credentials.record_check(user_id, provider)
        return {"ok": True, "category": "ok", "message": f"The key works and can use {info.label}.", "billable": False,
                "context_tokens": info.context_tokens, "output_tokens": info.output_tokens}

    # ================================================================== local model

    def local_recommendation(self, user_id: str) -> Dict:
        user_id = self._user(user_id)
        model = self.manifest[next(iter(self.manifest))]
        found = recommendation(self.settings.models_dir, model)
        status = self.provider_profiles(user_id)[0]
        latest = self.downloads.latest(user_id, model.key)
        free = 0
        try:
            import shutil

            target = self.settings.models_dir
            while not target.exists():
                target = target.parent
            free = shutil.disk_usage(target).free
        except OSError:
            pass
        placement = next((f["value"] for f in found["facts"] if f["name"] == "GPU offload"), "")
        return {
            "model_key": model.key, "display_name": model.display_name, "repository": model.repository,
            "revision": model.revision, "filename": model.file, "size_bytes": model.size, "sha256": model.sha256,
            "license": model.license, "license_url": model.license_url, "context_tokens": model.context_tokens,
            "max_output_tokens": model.max_output_tokens,
            "placement": "GPU" if placement.startswith("available") else "CPU",
            "destination": "Atlas's models folder (models/coding_model) on the machine running Atlas",
            "state": status["state"], "fits": not found["warnings"] and free > model.size,
            "hardware": [{"name": f["name"], "value": f["value"], "measured": True} for f in found["facts"]],
            "reasons": [found["reason"], model.notes], "warnings": found["warnings"], "free_disk_bytes": free,
            "active_download_id": latest["download_id"] if latest and latest["state"] in ("queued", "downloading",
                                                                                          "verifying") else "",
        }

    def start_download(self, user_id: str, model_key: str, client_request_id: str) -> Dict:
        return self.downloads.start(self._user(user_id), model_key or next(iter(self.manifest)), client_request_id or None)

    def get_download(self, user_id: str, download_id: str) -> Dict:
        return self.downloads.status(self._user(user_id), self._id(download_id, "download"))

    def cancel_download(self, user_id: str, download_id: str) -> Dict:
        return self.downloads.cancel(self._user(user_id), self._id(download_id, "download"))

    def retry_download(self, user_id: str, download_id: str) -> Dict:
        return self.downloads.retry(self._user(user_id), self._id(download_id, "download"))

    @staticmethod
    def _id(value: str, what: str) -> str:
        if not is_id(value):
            raise NotFound(what)
        return value

    # ================================================================== roots and workspaces

    def list_roots(self, user_id: str) -> Dict:
        user_id = self._user(user_id)
        roots = [{"root_id": r["root_id"], "display_name": r["display_name"],
                  "location": f"'{os.path.basename(r['canonical_path']) or r['display_name']}' on the machine running Atlas",
                  "available": r["available"], "granted_at": r["granted_at"]} for r in self.workspaces.roots(user_id)]
        return {"roots": roots, "grant_command": GRANT_COMMAND.format(user=user_id)}

    def list_root_entries(self, user_id: str, root_id: str, path: str) -> Dict:
        return self.workspaces.root_entries(self._user(user_id), root_id, path)

    def workspace_view(self, view: WorkspaceView) -> Dict:
        row = view.row
        state = row["state"]
        if row["status"] == "closed":
            state = "closed"
        elif row["kind"] == "project" and view.root is None:
            state = "missing"
        sessions = self.store.one("SELECT COUNT(*) AS n FROM coding_sessions WHERE workspace_id = ?",
                                  (row["workspace_id"],))["n"]
        return {
            "workspace_id": row["workspace_id"], "kind": row["kind"], "state": state,
            "display_name": row["display_name"], "location": view.location, "root_id": row["root_id"] or "",
            "relative_path": row["relative_path"] or "", "revision": row["revision"],
            "git_branch": view.git.get("branch", ""), "git_head": view.git.get("head", ""),
            "git_detached": bool(view.git.get("detached")), "has_git": bool(view.git.get("has_git")),
            "created_at": row["created_at"], "last_opened_at": row["last_opened_at"],
            "consents": self.workspaces.consents(row["workspace_id"]),
            "pending_proposals": self.changesets.count_pending(row["workspace_id"]),
            "warnings": view.warnings, "session_count": sessions,
        }

    def list_workspaces(self, user_id: str, limit: int, cursor: str) -> Dict:
        user_id = self._user(user_id)
        size = page_limit(limit)
        rows = self.workspaces.list(user_id, size + 1, decode_cursor(cursor, 2))
        more = len(rows) > size
        rows = rows[:size]
        items = [self.workspace_view(self.workspaces._view(r)) for r in rows]
        next_cursor = encode_cursor(rows[-1]["last_opened_at"], rows[-1]["workspace_id"]) if more and rows else ""
        return {"workspaces": items, "next_cursor": next_cursor}

    def create_workspace(self, user_id: str, kind: str, root_id: str, path: str, name: str,
                         client_request_id: str) -> Dict:
        user_id = self._user(user_id)
        if client_request_id and not is_client_id(client_request_id):
            raise Invalid("client_request_id is malformed.")
        request = client_request_id or None
        if kind == "standalone":
            row = self.workspaces.create_standalone(user_id, name, request)
        elif kind == "existing":
            row = self.workspaces.open_project(user_id, root_id, path, name, request)
        elif kind == "new":
            row = self.workspaces.create_project(user_id, root_id, path, name, request)
        else:
            raise Invalid("kind must be standalone, existing or new.")
        return self.workspace_view(self.workspaces.view(user_id, row["workspace_id"]))

    def get_workspace(self, user_id: str, workspace_id: str) -> Dict:
        user_id = self._user(user_id)
        view = self.workspaces.view(user_id, workspace_id)
        self.workspaces.touch(view.row)
        return self.workspace_view(view)

    def refresh_workspace(self, user_id: str, workspace_id: str) -> Dict:
        user_id = self._user(user_id)
        view = self.workspaces.refresh(user_id, workspace_id)
        if view.root is not None:
            RepositoryIndex(view.root, view.state_dir, self.settings.max_index_files, self.settings.max_file_bytes).refresh()
        return self.workspace_view(view)

    def close_workspace(self, user_id: str, workspace_id: str) -> Dict:
        user_id = self._user(user_id)
        self.workspaces.close(user_id, workspace_id)
        return self.workspace_view(self.workspaces.view(user_id, workspace_id))

    def promote_workspace(self, user_id: str, workspace_id: str, root_id: str, path: str, name: str,
                          expected_revision: int) -> Dict:
        user_id = self._user(user_id)
        self.workspaces.promote(user_id, workspace_id, root_id, path, name, expected_revision)
        return self.workspace_view(self.workspaces.view(user_id, workspace_id))

    def export_workspace(self, user_id: str, workspace_id: str) -> Dict:
        return self.workspaces.export(self._user(user_id), workspace_id)

    def set_consent(self, user_id: str, workspace_id: str, provider: str, granted: bool) -> Dict:
        user_id = self._user(user_id)
        if provider not in HOSTED:
            raise Invalid("Consent applies to hosted providers only.")
        self.workspaces.set_consent(user_id, workspace_id, provider, granted)
        if not granted:
            for run in self.store.all(f"SELECT run_id FROM coding_runs WHERE user_id = ? AND workspace_id = ? AND "
                                      f"provider = ? AND status IN {ACTIVE_RUNS}", (user_id, workspace_id, provider)):
                self._request_cancel(run["run_id"], "consent")
        return self.workspace_view(self.workspaces.view(user_id, workspace_id))

    # ================================================================== files

    def get_tree(self, user_id: str, workspace_id: str, path: str, cursor: str, limit: int) -> Dict:
        view = self.workspaces.view(self._user(user_id), workspace_id)
        relative = paths.clean_relative(path or "", allow_empty=True)
        if view.root is None:
            return {"path": relative, "entries": [], "next_cursor": ""}
        directory = paths.resolve(view.root, relative, expect="dir") if relative else view.root
        start = int(decode_cursor(cursor, 1)[0]) if cursor else 0
        size = page_limit(limit, 200, 500)
        entries = []
        with os.scandir(directory) as scan:
            children = sorted(scan, key=lambda e: (not e.is_dir(follow_symlinks=False), e.name.lower()))
        visible = []
        for entry in children:
            child = f"{relative}/{entry.name}" if relative else entry.name
            if child == ".atlas_coding" or entry.name in paths.EXCLUDED_DIRS:
                continue
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
                continue
            visible.append((entry.name, child, stat.S_ISDIR(info.st_mode), info.st_size))
        for name, child, is_dir, size_bytes in visible[start:start + size]:
            entries.append({"name": name, "path": child, "is_dir": is_dir, "size_bytes": 0 if is_dir else size_bytes,
                            "excluded": paths.is_excluded(child)})
        more = start + size < len(visible)
        return {"path": relative, "entries": entries, "next_cursor": encode_cursor(start + size) if more else ""}

    def get_file(self, user_id: str, workspace_id: str, path: str, session_id: str, changeset_id: str) -> Dict:
        user_id = self._user(user_id)
        view = self.workspaces.view(user_id, workspace_id)
        relative = paths.clean_relative(path)
        if paths.is_excluded(relative) or relative.startswith(".atlas_coding/"):
            raise Invalid("That file is excluded from coding (private, generated or sensitive).", code="PATH_EXCLUDED")
        if session_id or changeset_id:
            overlay_session = session_id
            if changeset_id:
                row = self.changesets.row(user_id, self._id(changeset_id, "changeset"))
                if row["workspace_id"] != workspace_id:
                    raise NotFound("changeset")
                overlay_session = row["session_id"]
            else:
                self.memory.require_session(user_id, self._id(session_id, "coding conversation"))
            overlay = self.changesets.overlay(view, overlay_session)
            present, text = overlay.get(relative)
            if present:
                if text is None:
                    return {"path": relative, "content": "", "sha256": "", "size_bytes": 0, "truncated": False,
                            "binary": False, "pending": True, "language": language_of(relative)}
                data = text.encode("utf-8")
                return {"path": relative, "content": text[:MAX_DISPLAY_BYTES], "sha256": sha256_bytes(data),
                        "size_bytes": len(data), "truncated": len(data) > MAX_DISPLAY_BYTES, "binary": False,
                        "pending": True, "language": language_of(relative)}
        if view.root is None:
            raise NotFound("file")
        data = paths.read_bytes(view.root, relative, self.settings.max_file_bytes)
        binary = paths.is_binary_name(relative) or looks_binary(data)
        content = "" if binary else data[:MAX_DISPLAY_BYTES].decode("utf-8", errors="replace")
        return {"path": relative, "content": content, "sha256": sha256_bytes(data), "size_bytes": len(data),
                "truncated": not binary and len(data) > MAX_DISPLAY_BYTES, "binary": binary, "pending": False,
                "language": language_of(relative)}

    def search_files(self, user_id: str, workspace_id: str, query: str, limit: int) -> Dict:
        view = self.workspaces.view(self._user(user_id), workspace_id)
        if view.root is None:
            return {"hits": [], "truncated": False, "engine": "none"}
        if not query or len(query) > 200:
            raise Invalid("Search for 1 to 200 characters.")
        index = RepositoryIndex(view.root, view.state_dir, self.settings.max_index_files, self.settings.max_file_bytes)
        result = index.search(query, limit=page_limit(limit, 50, 200), timeout=self.settings.tool_timeout_seconds)
        return {"hits": [{"path": p, "line": n, "text": t} for p, n, t in result.hits], "truncated": result.truncated,
                "engine": result.engine}

    # ================================================================== sessions and history

    def session_view(self, row: Dict, with_memory: bool = True) -> Dict:
        active = self.store.one(f"SELECT run_id FROM coding_runs WHERE session_id = ? AND status IN {ACTIVE_RUNS} "
                                "ORDER BY created_at DESC LIMIT 1", (row["session_id"],))
        pending = self.changesets.pending_for(row["session_id"])
        current = ""
        if with_memory:
            try:
                current = self.memory.read(self.workspaces.view(row["user_id"], row["workspace_id"]), row["session_id"])
            except NotFound:
                current = ""
        return {"session_id": row["session_id"], "workspace_id": row["workspace_id"], "title": row["title"],
                "status": row["status"], "created_at": row["created_at"], "updated_at": row["updated_at"],
                "active_run_id": active["run_id"] if active else "",
                "pending_changeset_id": pending["changeset_id"] if pending else "", "current_work": current}

    def list_sessions(self, user_id: str, workspace_id: str, limit: int, cursor: str) -> Dict:
        user_id = self._user(user_id)
        size = page_limit(limit)
        after = decode_cursor(cursor, 2)
        clauses, args = ["user_id = ?"], [user_id]
        if workspace_id:
            self.workspaces.row(user_id, workspace_id)
            clauses.append("workspace_id = ?")
            args.append(workspace_id)
        if after:
            clauses.append("(updated_at < ? OR (updated_at = ? AND session_id < ?))")
            args += [after[0], after[0], after[1]]
        rows = self.store.all(f"SELECT * FROM coding_sessions WHERE {' AND '.join(clauses)} "
                              "ORDER BY updated_at DESC, session_id DESC LIMIT ?", (*args, size + 1))
        more = len(rows) > size
        rows = rows[:size]
        return {"sessions": [self.session_view(r, with_memory=False) for r in rows],
                "next_cursor": encode_cursor(rows[-1]["updated_at"], rows[-1]["session_id"]) if more and rows else ""}

    def create_session(self, user_id: str, workspace_id: str, title: str, client_request_id: str) -> Dict:
        user_id = self._user(user_id)
        if client_request_id:
            if not is_client_id(client_request_id):
                raise Invalid("client_request_id is malformed.")
            again = self.store.one("SELECT * FROM coding_sessions WHERE user_id = ? AND client_request_id = ?",
                                   (user_id, client_request_id))
            if again:
                return self.session_view(again)
        self.workspaces.row(user_id, workspace_id)
        title = " ".join((title or "New coding conversation").split())[:120] or "New coding conversation"
        session_id = new_id()
        stamp = now()
        self.store.execute("INSERT INTO coding_sessions (session_id, workspace_id, user_id, title, created_at, updated_at, "
                           "client_request_id) VALUES (?,?,?,?,?,?,?)",
                           (session_id, workspace_id, user_id, title, stamp, stamp, client_request_id or None))
        return self.get_session(user_id, session_id)

    def get_session(self, user_id: str, session_id: str) -> Dict:
        row = self.memory.require_session(self._user(user_id), self._id(session_id, "coding conversation"))
        return self.session_view(row)

    def list_history(self, user_id: str, session_id: str, limit: int, cursor: str) -> Dict:
        user_id = self._user(user_id)
        self.memory.require_session(user_id, self._id(session_id, "coding conversation"))
        size = page_limit(limit)
        after = decode_cursor(cursor, 2)
        if after:
            rows = self.store.all("SELECT * FROM coding_history WHERE session_id = ? AND user_id = ? AND (created_at < ? OR "
                                  "(created_at = ? AND history_id < ?)) ORDER BY created_at DESC, history_id DESC LIMIT ?",
                                  (session_id, user_id, after[0], after[0], after[1], size + 1))
        else:
            rows = self.store.all("SELECT * FROM coding_history WHERE session_id = ? AND user_id = ? "
                                  "ORDER BY created_at DESC, history_id DESC LIMIT ?", (session_id, user_id, size + 1))
        more = len(rows) > size
        rows = rows[:size]
        items = [self._history_item(r) for r in reversed(rows)]
        return {"items": items,
                "next_cursor": encode_cursor(rows[-1]["created_at"], rows[-1]["history_id"]) if more and rows else ""}

    def _history_item(self, row: Dict) -> Dict:
        segments = []
        for segment in json.loads(row["segments_json"] or "[]"):
            if segment["kind"] == "code":
                artifact = self.store.one("SELECT content, language FROM coding_artifacts WHERE artifact_id = ? AND "
                                          "user_id = ?", (segment["artifact_id"], row["user_id"]))
                segments.append({"kind": "code", "artifact_id": segment["artifact_id"],
                                 "language": segment.get("language", ""), "code": artifact["content"] if artifact else ""})
            else:
                segments.append({"kind": "prose", "text": segment["text"]})
        return {"history_id": row["history_id"], "request": row["request"], "response": row["response"],
                "segments": segments, "status": row["status"], "created_at": row["created_at"],
                "completed_at": row["completed_at"] or "", "provider": row["provider"] or "",
                "model_id": row["model_id"] or "", "run_id": row["run_id"] or "", "changeset_id": row["changeset_id"] or "",
                "error_code": row["error_code"] or "", "files": json.loads(row["files_json"] or "[]")}

    def create_snapshot(self, user_id: str, session_id: str, label: str) -> Dict:
        user_id = self._user(user_id)
        session = self.memory.require_session(user_id, self._id(session_id, "coding conversation"))
        view = self.workspaces.view(user_id, session["workspace_id"])
        record = self.memory.snapshot(view, session, (label or "").strip()[:120], "requested by the user")
        return {"snapshot_id": record["snapshot_id"], "session_id": session_id, "label": record["label"],
                "created_at": record["created_at"], "summary": record["summary"]}

    # ================================================================== runs

    def run_view(self, row: Dict, deduplicated: bool = False) -> Dict:
        return {"run_id": row["run_id"], "session_id": row["session_id"], "status": row["status"],
                "provider": row["provider"], "model_id": row["model_id"], "profile_version": row["profile_version"],
                "correlation_id": row["correlation_id"], "history_id": row["history_id"],
                "changeset_id": row["changeset_id"] or "", "error_code": row["error_code"] or "",
                "message": row["message"] or "", "created_at": row["created_at"], "finished_at": row["finished_at"] or "",
                "cancel_requested": bool(row["cancel_requested"]), "last_sequence": row["last_sequence"],
                "deduplicated": deduplicated}

    def _run_row(self, user_id: str, run_id: str) -> Dict:
        row = self.store.one("SELECT * FROM coding_runs WHERE run_id = ? AND user_id = ?",
                             (self._id(run_id, "run"), user_id))
        if row is None:
            raise NotFound("run")
        return row

    def submit_turn(self, user_id: str, session_id: str, client_request_id: str, task: str, attachments: List[str],
                    expected_workspace_revision: int, expected_profile_version: int, correlation_id: str) -> Dict:
        user_id = self._user(user_id)
        if not is_client_id(client_request_id):
            raise Invalid("client_request_id is required (8-80 letters, digits, '.', '_', ':' or '-').")
        task = (task or "").strip()
        if not task:
            raise Invalid("Describe the task.")
        if len(task) > MAX_TASK_CHARS:
            raise PayloadTooLarge(f"Tasks are at most {MAX_TASK_CHARS} characters.")
        if len(attachments) > MAX_ATTACHMENTS:
            raise Invalid(f"Attach at most {MAX_ATTACHMENTS} files.")
        attachments = [paths.clean_relative(a) for a in attachments]
        payload = sha256_text(json.dumps([session_id, task, attachments]))
        with self.__submit_lock:
            again = self.store.one("SELECT * FROM coding_runs WHERE user_id = ? AND client_request_id = ?",
                                   (user_id, client_request_id))
            if again:
                if again["payload_sha"] != payload:
                    raise Invalid("That client_request_id was already used for a different request.",
                                  code="IDEMPOTENCY_MISMATCH", status="ALREADY_EXISTS")
                return self.run_view(again, deduplicated=True)
            session = self.memory.require_session(user_id, self._id(session_id, "coding conversation"))
            workspace = self.workspaces.row(user_id, session["workspace_id"])
            if workspace["status"] == "closed":
                raise Invalid("That workspace is closed; reopen it to continue.", code="WORKSPACE_CLOSED",
                              status="FAILED_PRECONDITION")
            profile = self.profiles.get(user_id)
            if not profile["provider"]:
                raise SetupRequired("Choose a model in Coding settings first.")
            if expected_profile_version and int(profile["version"]) != expected_profile_version:
                raise Stale("The model selection changed; review it and send again.", code="PROFILE_CHANGED")
            if expected_workspace_revision and int(workspace["revision"]) != expected_workspace_revision:
                raise Stale("The workspace changed since you last looked; reload and send again.",
                            code="WORKSPACE_CHANGED")
            credential_ref = self._check_provider(user_id, profile, workspace)
            if self.store.one(f"SELECT 1 FROM coding_runs WHERE session_id = ? AND status IN {ACTIVE_RUNS}", (session_id,)):
                raise Busy("A turn is already running in this conversation; wait for it or stop it.", retry_after=5)
            queued = self.store.one(f"SELECT COUNT(*) AS n FROM coding_runs WHERE status IN {ACTIVE_RUNS}")["n"]
            if queued >= self.settings.max_queued_turns + self.settings.workers:
                raise Busy("Coding is at capacity; try again shortly.", retry_after=15)
            run_id, history_id, stamp = new_id(), new_id(), now()
            with self.store.transaction():
                self.store.execute(
                    "INSERT INTO coding_history (history_id, user_id, session_id, request, status, created_at, run_id, "
                    "correlation_id, provider, model_id, files_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (history_id, user_id, session_id, task, "accepted", stamp, run_id, correlation_id or run_id,
                     profile["provider"], profile["model_id"], json.dumps(attachments)))
                self.store.execute(
                    "INSERT INTO coding_runs (run_id, user_id, session_id, workspace_id, client_request_id, payload_sha, "
                    "status, provider, model_id, profile_version, credential_ref, correlation_id, history_id, created_at, "
                    "updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (run_id, user_id, session_id, workspace["workspace_id"], client_request_id, payload, "QUEUED",
                     profile["provider"], profile["model_id"], profile["version"], credential_ref,
                     correlation_id or run_id, history_id, stamp, stamp))
                self.store.execute("UPDATE coding_sessions SET updated_at = ? WHERE session_id = ?", (stamp, session_id))
                self._emit(run_id, "status", "Queued", "QUEUED")
            handle = RunHandle(run_id)
            with self.__handles_lock:
                self.__handles[run_id] = handle
        self.pool.submit(self._execute, run_id, attachments)
        return self.run_view(self._run_row(user_id, run_id))

    def _check_provider(self, user_id: str, profile: Dict, workspace: Dict) -> str | None:
        provider = profile["provider"]
        if provider == "scripted":
            if not self.settings.test_provider:
                raise SetupRequired("The test provider is not enabled.")
            return None
        if provider == "local":
            model = self.manifest.get(profile["model_id"])
            if model is None or not self.downloads.installed(model):
                raise SetupRequired("The local coding model is not downloaded yet. Download it in Coding settings, "
                                    "or choose a hosted provider.", code="MODEL_NOT_INSTALLED")
            return None
        self._hosted_allowed(provider)
        reference = self.credentials.reference(user_id, provider)
        if reference is None:
            raise SetupRequired(f"Add an API key for {LABELS[provider]} in Coding settings first.",
                                code="CREDENTIAL_REQUIRED")
        if provider not in self.workspaces.consents(workspace["workspace_id"]):
            raise ConsentRequired(f"Allow {LABELS[provider]} to receive context from this workspace first. Atlas sends "
                                  "the task, selected file contents and conversation notes to the provider.")
        return reference

    def get_run(self, user_id: str, run_id: str) -> Dict:
        return self.run_view(self._run_row(self._user(user_id), run_id))

    def list_run_events(self, user_id: str, run_id: str, after: int, limit: int) -> Dict:
        user_id = self._user(user_id)
        run = self._run_row(user_id, run_id)
        size = page_limit(limit, 100, 500)
        oldest = self.store.one("SELECT MIN(sequence) AS s FROM coding_run_events WHERE run_id = ?", (run_id,))["s"]
        expired = bool(oldest and after and after < oldest - 1)
        rows = self.store.all("SELECT * FROM coding_run_events WHERE run_id = ? AND sequence > ? ORDER BY sequence LIMIT ?",
                              (run_id, max(0, after), size))
        events = [{"sequence": r["sequence"], "run_id": run_id, "type": r["type"], "created_at": r["created_at"],
                   "text": r["text"], "status": r["status"], "paths": json.loads(r["paths_json"]),
                   "terminal": bool(r["terminal"])} for r in rows]
        return {"events": events, "run": self.run_view(run), "terminal": run["status"] in TERMINAL_RUNS,
                "cursor_expired": expired}

    def cancel_run(self, user_id: str, run_id: str) -> Dict:
        user_id = self._user(user_id)
        run = self._run_row(user_id, run_id)
        if run["status"] in ACTIVE_RUNS:
            self._request_cancel(run_id, "cancelled")
        return self.run_view(self._run_row(user_id, run_id))

    def _request_cancel(self, run_id: str, reason: str) -> None:
        self.store.execute("UPDATE coding_runs SET cancel_requested = 1, updated_at = ? WHERE run_id = ?", (now(), run_id))
        with self.__handles_lock:
            handle = self.__handles.get(run_id)
        if handle is not None:
            handle.cancel.set()
            handle.reason = reason
            self._abort(handle)
        run = self.store.one("SELECT * FROM coding_runs WHERE run_id = ?", (run_id,))
        if run and run["status"] == "QUEUED" and handle is None:
            self._cancelled(run, reason)

    @staticmethod
    def _abort(handle: RunHandle) -> None:
        session = handle.session
        if session is not None:
            try:
                session.abort()
            except Exception:
                pass

    def _emit(self, run_id: str, kind: str, text: str, status: str = "", paths_: List[str] | None = None,
              terminal: bool = False) -> None:
        with self.store.transaction():
            self.store.execute("UPDATE coding_runs SET last_sequence = last_sequence + 1, updated_at = ? WHERE run_id = ?",
                               (now(), run_id))
            sequence = self.store.one("SELECT last_sequence FROM coding_runs WHERE run_id = ?", (run_id,))["last_sequence"]
            self.store.execute("INSERT INTO coding_run_events (run_id, sequence, type, created_at, text, status, paths_json, "
                               "terminal) VALUES (?,?,?,?,?,?,?,?)",
                               (run_id, sequence, kind, now(), text[:2000], status, json.dumps((paths_ or [])[:20]),
                                1 if terminal else 0))
            if sequence > self.settings.event_retention:
                self.store.execute("DELETE FROM coding_run_events WHERE run_id = ? AND sequence <= ? AND terminal = 0",
                                   (run_id, sequence - self.settings.event_retention))

    def _set_status(self, run_id: str, status: str, text: str) -> None:
        self.store.execute("UPDATE coding_runs SET status = ?, updated_at = ? WHERE run_id = ? AND status IN "
                           f"{ACTIVE_RUNS}", (status, now(), run_id))
        self._emit(run_id, "status", text, status)

    def _finish_run(self, run: Dict, status: str, code: str, message: str, history_status: str,
                    changeset_id: str | None = None) -> None:
        stamp = now()
        with self.store.transaction():
            self.store.execute("UPDATE coding_runs SET status = ?, error_code = ?, message = ?, finished_at = ?, "
                               "changeset_id = COALESCE(?, changeset_id), updated_at = ? WHERE run_id = ?",
                               (status, code or None, message, stamp, changeset_id, stamp, run["run_id"]))
            self.store.execute("UPDATE coding_history SET status = ?, completed_at = ?, error_code = ? WHERE history_id = ? "
                               "AND status IN ('accepted', 'running')", (history_status, stamp, code or None,
                                                                         run["history_id"]))
            self._emit(run["run_id"], "error" if status in ("FAILED", "INTERRUPTED") else "status", message, status,
                       terminal=True)

    def _cancelled(self, run: Dict, reason: str) -> None:
        if reason == "revoked":
            self._finish_run(run, "CANCELLED", "CREDENTIAL_REVOKED",
                             "Stopped: the provider key was replaced or removed.", "cancelled")
        elif reason == "consent":
            self._finish_run(run, "CANCELLED", "CONSENT_WITHDRAWN",
                             "Stopped: consent for this provider was withdrawn.", "cancelled")
        else:
            self._finish_run(run, "CANCELLED", "", "Stopped at your request. Nothing was changed.", "cancelled")

    # ------------------------------------------------------------------ the turn itself

    def _execute(self, run_id: str, attachments: List[str]) -> None:
        run = self.store.one("SELECT * FROM coding_runs WHERE run_id = ?", (run_id,))
        with self.__handles_lock:
            handle = self.__handles.get(run_id)
        if run is None or handle is None:
            return
        try:
            if handle.cancel.is_set() or run["cancel_requested"]:
                raise Cancelled(handle.reason)
            self._run_turn(run, handle, attachments)
        except Cancelled as stopped:
            reason = handle.reason if handle.reason != "cancelled" else stopped.reason
            self._cancelled(run, reason if reason in ("revoked", "consent") else stopped.reason)
        except CodingError as error:
            self._finish_run(run, "FAILED", error.code, error.message, "failed")
        except Exception as error:
            logger.exception("Coding turn %s failed unexpectedly: %s", run_id, error.__class__.__name__)
            self._finish_run(run, "FAILED", "INTERNAL", "The turn failed unexpectedly. Nothing was changed.", "failed")
        finally:
            with self.__handles_lock:
                self.__handles.pop(run_id, None)
            try:
                session = self.store.one("SELECT * FROM coding_sessions WHERE session_id = ?", (run["session_id"],))
                self.memory.refresh(self.workspaces.view(run["user_id"], run["workspace_id"]), session)
            except Exception as error:
                logger.warning("Could not refresh coding memory: %s", error.__class__.__name__)

    def _provider_for(self, run: Dict):
        name = run["provider"]
        if name == "scripted":
            return self.scripted, 2048, ""
        if name == "local":
            model = self.manifest[run["model_id"]]
            return LocalProvider(self.runtime, model), model.max_output_tokens, LOCAL_PROTOCOL
        key, reference = self.credentials.open(run["user_id"], name)
        if reference != run["credential_ref"]:
            raise Cancelled("revoked")
        info = self.__model_info.get((name, run["model_id"]))
        window = min(info.context_tokens if info and info.context_tokens else hosted.DEFAULT_CONTEXT,
                     self.settings.hosted_context_cap)
        output = min(info.output_tokens if info and info.output_tokens else self.settings.hosted_output_cap,
                     self.settings.hosted_output_cap)
        return hosted.HostedProvider(name, run["model_id"], key.reveal(), window, output, self.client_factory), output, ""

    def _authorized(self, run: Dict) -> Callable[[], bool]:
        if run["provider"] not in HOSTED:
            return lambda: True

        def check() -> bool:
            return (self.credentials.reference(run["user_id"], run["provider"]) == run["credential_ref"]
                    and run["provider"] in self.workspaces.consents(run["workspace_id"]))
        return check

    def _run_turn(self, run: Dict, handle: RunHandle, attachments: List[str]) -> None:
        run_id, user_id = run["run_id"], run["user_id"]
        deadline = time.monotonic() + self.settings.turn_deadline_seconds
        self.store.execute("UPDATE coding_history SET status = 'running' WHERE history_id = ?", (run["history_id"],))
        self._set_status(run_id, "RETRIEVING", "Gathering context")
        session = self.memory.require_session(user_id, run["session_id"])
        view = self.workspaces.view(user_id, run["workspace_id"])
        index = None
        if view.root is not None:
            index = RepositoryIndex(view.root, view.state_dir, self.settings.max_index_files, self.settings.max_file_bytes)
            counts = index.refresh()
            self._emit(run_id, "activity", f"Indexed the workspace ({counts['added'] + counts['changed']} updated, "
                                           f"{counts['unchanged']} unchanged, {counts['removed']} removed)", "RETRIEVING")
        elif view.row["kind"] == "project":
            raise CodingError("The project folder is missing or not accessible.", code="ROOT_UNAVAILABLE",
                              status="FAILED_PRECONDITION")
        overlay = self.changesets.overlay(view, run["session_id"])
        executor = ToolExecutor(view.root, index, self.settings, overlay, handle.cancel.is_set)
        attached = []
        for relative in attachments:
            result = executor.run("read_file", {"path": relative})
            if result.error:
                self._emit(run_id, "activity", f"Could not attach {relative}", "RETRIEVING", [relative])
                continue
            evidence = next((e.evidence_id for e in reversed(list(executor.evidence.values())) if e.path == relative), "")
            attached.append({"path": relative, "text": result.text, "evidence": evidence})
        provider, output, protocol = self._provider_for(run)
        pending = self.changesets.pending_for(run["session_id"])
        history = self.store.all("SELECT request, response, status FROM coding_history WHERE session_id = ? AND "
                                 "history_id != ? ORDER BY created_at DESC LIMIT 4", (run["session_id"], run["history_id"]))
        plan = C.build(
            count=provider.count, window=provider.context_tokens(), output=output, task=self._task(run), protocol=protocol,
            workspace={"kind": view.row["kind"], "name": view.row["display_name"],
                       "description": "Standalone workspace (no project folder yet)." if view.row["kind"] == "standalone"
                       else f"Project folder{'; Git branch ' + view.git.get('branch', '') if view.git.get('branch') else ''}."},
            pending={"summary": pending["summary"], "diff": overlay.diff} if pending else None,
            current_work=self.memory.read(view, run["session_id"]),
            instructions=instructions.load(view.root, self._task(run)),
            history=list(reversed(history)), repository_map=index.summary() if index else "", attachments=attached)
        note = f"Context: {plan.tokens} of {plan.budget} tokens"
        if plan.omitted:
            note += "; left out to fit: " + ", ".join(plan.omitted[:6])
        self._emit(run_id, "activity", note, "RETRIEVING")
        self._set_status(run_id, "GENERATING", f"Working with {LABELS.get(run['provider'], run['provider'])} · {run['model_id']}")

        def remember(model_session) -> None:
            handle.session = model_session
            if handle.cancel.is_set():
                self._abort(handle)

        hooks = TurnHooks(
            emit=lambda kind, text, status, paths_: self._emit(run_id, kind, text, status, paths_),
            cancelled=handle.cancel.is_set, authorized=self._authorized(run),
            stage=lambda summary, edits, hashes: self.changesets.stage(user_id, view, run["session_id"], run_id, summary,
                                                                       edits, hashes),
            on_session=remember)
        try:
            result = self.engine.run(provider, plan, executor, hooks, output, deadline)
        except CodingError:
            if handle.cancel.is_set():
                raise Cancelled(handle.reason) from None
            raise
        if handle.cancel.is_set():
            raise Cancelled(handle.reason)
        self._complete(run, result)

    def _task(self, run: Dict) -> str:
        return self.store.one("SELECT request FROM coding_history WHERE history_id = ?", (run["history_id"],))["request"]

    def _complete(self, run: Dict, result) -> None:
        stamp = now()
        stored, prose = [], []
        with self.store.transaction():
            for segment in result.segments:
                if segment.kind == "code":
                    artifact_id = new_id()
                    self.store.execute("INSERT INTO coding_artifacts (artifact_id, user_id, history_id, kind, language, "
                                       "content, created_at) VALUES (?,?,?,?,?,?,?)",
                                       (artifact_id, run["user_id"], run["history_id"], "code", segment.language,
                                        segment.text[:A.MAX_TEXT], stamp))
                    stored.append({"kind": "code", "artifact_id": artifact_id, "language": segment.language})
                else:
                    stored.append({"kind": "prose", "text": segment.text})
                    prose.append(segment.text)
            changeset_id = result.changeset["changeset_id"] if result.changeset else None
            status = "proposed" if result.kind == "proposal" else "completed"
            self.store.execute("UPDATE coding_history SET response = ?, segments_json = ?, status = ?, completed_at = ?, "
                               "model_id = ?, changeset_id = ?, files_json = ? WHERE history_id = ?",
                               ("\n\n".join(prose), json.dumps(stored), status, stamp, run["model_id"], changeset_id,
                                json.dumps(result.paths[:50]), run["history_id"]))
            note = ""
            if result.model and result.model not in (run["model_id"], SCRIPTED_MODEL) and run["provider"] in HOSTED \
                    and not result.model.startswith(run["model_id"]):
                note = f" (answered by {result.model}, which the provider substituted)"
            if result.kind == "proposal":
                self.store.execute("UPDATE coding_runs SET status = 'PROPOSED', changeset_id = ?, finished_at = ?, "
                                   "message = ?, updated_at = ? WHERE run_id = ?",
                                   (changeset_id, stamp, "Proposal ready for review. Nothing has been written.", stamp,
                                    run["run_id"]))
                self._emit(run["run_id"], "proposal", "Proposal ready for review (not applied, not executed)" + note,
                           "PROPOSED", result.paths[:20], terminal=True)
            else:
                self.store.execute("UPDATE coding_runs SET status = 'COMPLETED', finished_at = ?, message = ?, updated_at = ? "
                                   "WHERE run_id = ?", (stamp, "Answered." if result.kind == "final" else
                                                        "Asked a clarifying question.", stamp, run["run_id"]))
                self._emit(run["run_id"], "final", ("Asked a question" if result.kind == "clarify" else "Answered") + note,
                           "COMPLETED", result.paths[:20], terminal=True)
        logger.info("Coding turn %s finished as %s after %s rounds (%s in, %s out tokens)", run["run_id"], result.kind,
                    result.rounds, result.input_tokens, result.output_tokens)

    # ================================================================== changesets

    def changeset_view(self, user_id: str, row: Dict) -> Dict:
        manifest = json.loads(row["manifest_json"])
        return {
            "changeset_id": row["changeset_id"], "session_id": row["session_id"], "workspace_id": row["workspace_id"],
            "revision": row["revision"], "state": row["state"], "summary": row["summary"],
            "files": [{"path": e["path"], "operation": e["operation"], "new_path": e.get("new_path", ""),
                       "additions": e["additions"], "deletions": e["deletions"], "diff": e["diff"],
                       "before_sha256": e["base_sha"], "after_sha256": e["after_sha"], "state": e["state"],
                       "warnings": e.get("warnings", [])} for e in manifest["files"]],
            "warnings": json.loads(row["warnings_json"] or "[]"), "created_at": row["created_at"],
            "updated_at": row["updated_at"], "executed": False, "can_undo": self.changesets.can_undo(user_id, row),
            "conflicts": manifest.get("conflicts", []),
        }

    def get_changeset(self, user_id: str, changeset_id: str) -> Dict:
        user_id = self._user(user_id)
        return self.changeset_view(user_id, self.changesets.row(user_id, self._id(changeset_id, "changeset")))

    def _changeset_action(self, user_id: str, changeset_id: str, revision: int, action: str) -> Dict:
        user_id = self._user(user_id)
        row = self.changesets.row(user_id, self._id(changeset_id, "changeset"))
        if action in ("apply", "discard") and self.store.one(
                f"SELECT 1 FROM coding_runs WHERE session_id = ? AND status IN {ACTIVE_RUNS}", (row["session_id"],)):
            raise Busy("A turn is still running in this conversation and may revise this proposal; wait for it.",
                       retry_after=5)
        if action == "apply":
            row = self.changesets.apply(user_id, changeset_id, revision)
        elif action == "discard":
            row = self.changesets.discard(user_id, changeset_id, revision)
        else:
            row = self.changesets.undo(user_id, changeset_id, revision)
        label = {"applied": "applied", "discarded": "discarded", "undone": "undone"}.get(row["state"])
        if label:
            self.store.execute("UPDATE coding_history SET status = ? WHERE changeset_id = ? AND user_id = ?",
                               (label if label != "undone" else "completed", changeset_id, user_id))
        try:
            session = self.memory.require_session(user_id, row["session_id"])
            view = self.workspaces.view(user_id, row["workspace_id"])
            self.memory.refresh(view, session)
            if row["state"] == "applied":
                self.memory.snapshot(view, session, "after apply", f"applied changeset {changeset_id[:8]}")
        except Exception as error:
            logger.warning("Could not refresh coding memory after %s: %s", action, error.__class__.__name__)
        return self.changeset_view(user_id, row)

    def apply_changeset(self, user_id: str, changeset_id: str, revision: int) -> Dict:
        return self._changeset_action(user_id, changeset_id, revision, "apply")

    def discard_changeset(self, user_id: str, changeset_id: str, revision: int) -> Dict:
        return self._changeset_action(user_id, changeset_id, revision, "discard")

    def undo_changeset(self, user_id: str, changeset_id: str, revision: int) -> Dict:
        return self._changeset_action(user_id, changeset_id, revision, "undo")
