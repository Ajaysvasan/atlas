"""CL-02: workspace identity, approved roots, standalone storage, projects, promotion and recovery.

Every coding conversation lives in exactly one workspace. A standalone
workspace starts virtual and is materialised under the owner's private Atlas
storage on first use; a project workspace is a folder under a root the owner
granted with the local setup command (scripts/coding_grant_root.py). The
registry (coding.db) is the authority on identity and location; workspace.json
in a folder is a hint that is never proof of ownership.
"""

import io
import json
import os
import shutil
import stat
import threading
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from coding_layer import paths
from coding_layer.common import is_id, new_id, now, sha256_bytes, user_dir_name
from coding_layer.errors import Conflict, Invalid, NotFound, PayloadTooLarge, RootUnavailable, Stale
from coding_layer.settings import CodingSettings
from coding_layer.store import CodingStore
from config import get_logger
from portability import files as portable

logger = get_logger(__name__)

STATE_DIR = ".atlas_coding"
CONFIG_DIR = ".atlas"
METADATA = "workspace.json"
METADATA_VERSION = 1
MAX_NAME_CHARS = 80
EXCLUDE_LINE = ".atlas_coding/"


@dataclass
class WorkspaceView:
    row: Dict
    root: Path | None                  # where files live; None while virtual or missing
    state_dir: Path                    # .atlas_coding for this workspace (in the folder or private)
    location: str
    git: Dict = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def workspace_id(self) -> str:
        return self.row["workspace_id"]

    @property
    def revision(self) -> int:
        return int(self.row["revision"])


def clean_name(name: str, *, folder: bool = False) -> str:
    name = (name or "").strip()
    if not name:
        raise Invalid("A name is required.")
    if len(name) > MAX_NAME_CHARS:
        raise Invalid(f"Names are at most {MAX_NAME_CHARS} characters.")
    if any(ord(ch) < 32 for ch in name):
        raise Invalid("Names cannot contain control characters.")
    if folder:
        paths.clean_relative(name)
        if "/" in name or name.startswith("."):
            raise Invalid("A folder name is one segment and cannot start with a dot.")
    return name


def git_hints(root: Path) -> Dict:
    """Branch and HEAD read from .git without running git; never follows links."""
    dot_git = root / ".git"
    try:
        info = os.lstat(dot_git)
    except OSError:
        return {"has_git": False}
    if stat.S_ISREG(info.st_mode):
        return {"has_git": True, "branch": "", "head": "", "detached": False}
    if not stat.S_ISDIR(info.st_mode):
        return {"has_git": False}
    try:
        head = (dot_git / "HEAD").read_text(encoding="utf-8", errors="replace")[:512].strip()
    except OSError:
        return {"has_git": True, "branch": "", "head": "", "detached": False}
    if head.startswith("ref: refs/heads/"):
        branch = head[len("ref: refs/heads/"):]
        sha = ""
        ref = dot_git / "refs" / "heads" / branch
        try:
            if ".." not in branch and not os.path.islink(ref):
                sha = ref.read_text(encoding="utf-8", errors="replace")[:64].strip()
        except OSError:
            try:
                for line in (dot_git / "packed-refs").read_text(encoding="utf-8", errors="replace").splitlines()[:20000]:
                    if line.endswith(f" refs/heads/{branch}"):
                        sha = line.split(" ", 1)[0]
                        break
            except OSError:
                pass
        return {"has_git": True, "branch": branch[:200], "head": sha[:40], "detached": False}
    return {"has_git": True, "branch": "", "head": head[:40], "detached": True}


def _trusted_root(root: Path) -> bool:
    """Per-user state may live in the folder only if nobody else can write there."""
    if os.name == "nt":
        return True
    try:
        info = os.stat(root)
    except OSError:
        return False
    return info.st_uid == os.getuid() and not (info.st_mode & 0o022)


class WorkspaceManager:
    def __init__(self, store: CodingStore, settings: CodingSettings) -> None:
        self.store = store
        self.settings = settings
        self.__locks: Dict[str, threading.RLock] = {}
        self.__locks_guard = threading.Lock()

    # ------------------------------------------------------------------ locks

    def lock(self, workspace_id: str) -> threading.RLock:
        """Serialises commits (apply, undo, promote) per workspace; never held during inference."""
        with self.__locks_guard:
            return self.__locks.setdefault(workspace_id, threading.RLock())

    # ------------------------------------------------------------------ roots

    def grant_root(self, user_id: str, folder: Path | str, display_name: str | None = None) -> Dict:
        """Trusted local setup only: registers a parent folder this account may open projects under."""
        canonical = paths.canonical_root(folder)
        if str(canonical) in (os.path.abspath(os.sep), str(Path.home())):
            raise Invalid("Grant a projects folder, not the whole disk or home directory.")
        data = os.path.realpath(str(self.settings.data_dir))
        if str(canonical).startswith(data) or data.startswith(str(canonical) + os.sep):
            raise Invalid("Atlas's own storage cannot be granted as a projects folder.")
        existing = self.store.one("SELECT * FROM coding_roots WHERE user_id = ? AND canonical_path = ?",
                                  (user_id, str(canonical)))
        stamp = now()
        if existing:
            self.store.execute("UPDATE coding_roots SET revoked_at = NULL, display_name = ? WHERE root_id = ?",
                               (display_name or existing["display_name"], existing["root_id"]))
            return self.store.one("SELECT * FROM coding_roots WHERE root_id = ?", (existing["root_id"],))
        root_id = new_id()
        self.store.execute(
            "INSERT INTO coding_roots (root_id, user_id, display_name, canonical_path, granted_at) VALUES (?,?,?,?,?)",
            (root_id, user_id, clean_name(display_name or canonical.name or "Projects"), str(canonical), stamp))
        return self.store.one("SELECT * FROM coding_roots WHERE root_id = ?", (root_id,))

    def revoke_root(self, user_id: str, root_id: str) -> bool:
        return self.store.execute("UPDATE coding_roots SET revoked_at = ? WHERE root_id = ? AND user_id = ?",
                                  (now(), root_id, user_id)) > 0

    def roots(self, user_id: str) -> List[Dict]:
        rows = self.store.all("SELECT * FROM coding_roots WHERE user_id = ? AND revoked_at IS NULL "
                              "ORDER BY display_name, root_id", (user_id,))
        for row in rows:
            row["available"] = os.path.isdir(row["canonical_path"])
        return rows

    def root_path(self, user_id: str, root_id: str) -> Path:
        if not is_id(root_id):
            raise NotFound("project folder")
        row = self.store.one("SELECT * FROM coding_roots WHERE root_id = ? AND user_id = ? AND revoked_at IS NULL",
                             (root_id, user_id))
        if row is None:
            raise NotFound("project folder")
        try:
            canonical = paths.canonical_root(row["canonical_path"])
        except NotFound:
            raise RootUnavailable("That projects folder is not available on the machine running Atlas.") from None
        if str(canonical) != row["canonical_path"]:
            raise RootUnavailable("That projects folder moved or became a link; grant it again.")
        return canonical

    def root_entries(self, user_id: str, root_id: str, relative: str, limit: int = 500) -> Dict:
        root = self.root_path(user_id, root_id)
        relative = paths.clean_relative(relative or "", allow_empty=True)
        directory = paths.resolve(root, relative, expect="dir") if relative else root
        entries, truncated = [], False
        try:
            with os.scandir(directory) as scan:
                children = sorted(scan, key=lambda entry: entry.name.lower())
        except OSError:
            raise RootUnavailable("That folder cannot be read.") from None
        for entry in children:
            child = f"{relative}/{entry.name}" if relative else entry.name
            if entry.name.startswith(".") or paths.is_excluded(child):
                continue
            try:
                if not stat.S_ISDIR(entry.stat(follow_symlinks=False).st_mode):
                    continue
            except OSError:
                continue
            if len(entries) >= limit:
                truncated = True
                break
            entries.append({"name": entry.name, "path": child,
                            "is_workspace": os.path.isfile(os.path.join(entry.path, STATE_DIR, METADATA)),
                            "has_git": os.path.lexists(os.path.join(entry.path, ".git"))})
        return {"root_id": root_id, "path": relative, "entries": entries, "truncated": truncated}

    # ------------------------------------------------------------------ registry

    def _private_dir(self, user_id: str, workspace_id: str) -> Path:
        return self.settings.users_dir / user_dir_name(user_id) / "workspaces" / workspace_id

    def row(self, user_id: str, workspace_id: str) -> Dict:
        if not is_id(workspace_id):
            raise NotFound("workspace")
        row = self.store.one("SELECT * FROM coding_workspaces WHERE workspace_id = ? AND user_id = ?",
                             (workspace_id, user_id))
        if row is None:
            raise NotFound("workspace")
        return row

    def view(self, user_id: str, workspace_id: str) -> WorkspaceView:
        return self._view(self.row(user_id, workspace_id))

    def _view(self, row: Dict) -> WorkspaceView:
        private = Path(row["private_dir"])
        warnings: List[str] = []
        if row["kind"] == "standalone":
            files = private / "files"
            root = files if row["state"] != "virtual" and files.is_dir() else None
            state_dir = files / STATE_DIR
            location = "Atlas storage on the machine running Atlas (standalone)"
        else:
            root = None
            state_dir = private / "state"
            location = "missing project folder"
            try:
                parent = self.root_path(row["user_id"], row["root_id"])
                candidate = paths.resolve(parent, row["relative_path"], expect="dir")
                root = Path(os.path.realpath(str(candidate)))
                if self._folder_state(row, root):
                    state_dir = root / STATE_DIR
                location = f"{self._root_name(row)} / {row['relative_path']} (on the machine running Atlas)"
            except (NotFound, RootUnavailable, paths.PathRejected):
                warnings.append("The project folder is missing or no longer accessible.")
        git = git_hints(root) if root is not None else {"has_git": False}
        return WorkspaceView(row, root, state_dir, location, git, warnings)

    def _folder_state(self, row: Dict, root: Path) -> bool:
        """True when this workspace may keep its private state inside the project folder."""
        meta = json.loads(row["promotion_json"] or "{}").get("private_state")
        return not meta and _trusted_root(root)

    def _root_name(self, row: Dict) -> str:
        root = self.store.one("SELECT display_name FROM coding_roots WHERE root_id = ?", (row["root_id"],))
        return root["display_name"] if root else "Projects"

    def list(self, user_id: str, limit: int, after: tuple | None) -> List[Dict]:
        if after is None:
            return self.store.all("SELECT * FROM coding_workspaces WHERE user_id = ? "
                                  "ORDER BY last_opened_at DESC, workspace_id DESC LIMIT ?", (user_id, limit))
        return self.store.all(
            "SELECT * FROM coding_workspaces WHERE user_id = ? AND (last_opened_at < ? OR "
            "(last_opened_at = ? AND workspace_id < ?)) ORDER BY last_opened_at DESC, workspace_id DESC LIMIT ?",
            (user_id, after[0], after[0], after[1], limit))

    def _by_request(self, user_id: str, client_request_id: str | None) -> Dict | None:
        if not client_request_id:
            return None
        return self.store.one("SELECT * FROM coding_workspaces WHERE user_id = ? AND client_request_id = ?",
                              (user_id, client_request_id))

    def touch(self, row: Dict) -> None:
        self.store.execute("UPDATE coding_workspaces SET last_opened_at = ? WHERE workspace_id = ?",
                           (now(), row["workspace_id"]))

    def bump_revision(self, workspace_id: str) -> int:
        with self.store.transaction():
            self.store.execute("UPDATE coding_workspaces SET revision = revision + 1, updated_at = ? "
                               "WHERE workspace_id = ?", (now(), workspace_id))
            return int(self.store.one("SELECT revision FROM coding_workspaces WHERE workspace_id = ?",
                                      (workspace_id,))["revision"])

    # ------------------------------------------------------------------ creation

    def create_standalone(self, user_id: str, name: str = "", client_request_id: str | None = None) -> Dict:
        existing = self._by_request(user_id, client_request_id)
        if existing:
            return existing
        workspace_id = new_id()
        stamp = now()
        self.store.execute(
            "INSERT INTO coding_workspaces (workspace_id, user_id, kind, state, display_name, private_dir, "
            "created_at, updated_at, last_opened_at, client_request_id) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (workspace_id, user_id, "standalone", "virtual", clean_name(name or "Standalone workspace"),
             str(self._private_dir(user_id, workspace_id)), stamp, stamp, stamp, client_request_id))
        return self.row(user_id, workspace_id)

    def materialize(self, user_id: str, workspace_id: str) -> WorkspaceView:
        """A virtual standalone workspace gets its private folder, atomically, on first use."""
        with self.lock(workspace_id):
            row = self.row(user_id, workspace_id)
            if row["kind"] != "standalone" or row["state"] != "virtual":
                return self._view(row)
            private = Path(row["private_dir"])
            private.parent.mkdir(parents=True, exist_ok=True)
            _owner_only(self.settings.users_dir)
            staging = private.parent / f".{workspace_id}.materializing"
            shutil.rmtree(staging, ignore_errors=True)
            (staging / "files" / STATE_DIR).mkdir(parents=True)
            (staging / "files" / STATE_DIR).chmod(0o700)
            _owner_only(staging)
            self._write_metadata(staging / "files" / STATE_DIR, row)
            if private.exists():
                shutil.rmtree(staging, ignore_errors=True)
            else:
                os.replace(staging, private)
            self.store.execute("UPDATE coding_workspaces SET state = 'materialized', updated_at = ? "
                               "WHERE workspace_id = ?", (now(), workspace_id))
            return self.view(user_id, workspace_id)

    def open_project(self, user_id: str, root_id: str, relative: str, name: str = "",
                     client_request_id: str | None = None) -> Dict:
        existing = self._by_request(user_id, client_request_id)
        if existing:
            return existing
        parent = self.root_path(user_id, root_id)
        relative = paths.clean_relative(relative)
        folder = Path(os.path.realpath(str(paths.resolve(parent, relative, expect="dir"))))
        if folder == parent:
            raise Invalid("Open a folder inside the granted projects folder.")
        same = self.store.one("SELECT * FROM coding_workspaces WHERE user_id = ? AND kind = 'project' AND "
                              "root_id = ? AND relative_path = ?", (user_id, root_id, relative))
        if same:
            self._reopen(same, folder)
            return self.row(user_id, same["workspace_id"])
        warnings: List[str] = []
        hinted = self._read_metadata(folder / STATE_DIR, warnings)
        private_state = not _trusted_root(folder)
        workspace_id = new_id()
        if hinted and is_id(hinted.get("workspace_id")):
            mine = self.store.one("SELECT * FROM coding_workspaces WHERE workspace_id = ?", (hinted["workspace_id"],))
            if mine and mine["user_id"] == user_id and mine["kind"] == "project":
                old = self._view(mine)
                if old.root is None:
                    # The registered folder is gone and this one carries its identity: a move.
                    with self.store.transaction():
                        self.store.execute(
                            "UPDATE coding_workspaces SET root_id = ?, relative_path = ?, revision = revision + 1, "
                            "updated_at = ?, last_opened_at = ? WHERE workspace_id = ?",
                            (root_id, relative, now(), now(), mine["workspace_id"]))
                    logger.info("Workspace %s reconciled as moved", mine["workspace_id"])
                    return self.row(user_id, mine["workspace_id"])
                warnings.append("This folder is a copy of another workspace, so it was given its own identity.")
            elif mine and mine["user_id"] != user_id:
                # Another account's identity: never attached, and its metadata is left alone.
                private_state = True
        stamp = now()
        promotion = json.dumps({"private_state": True}) if private_state else None
        self.store.execute(
            "INSERT INTO coding_workspaces (workspace_id, user_id, kind, state, display_name, root_id, relative_path, "
            "private_dir, created_at, updated_at, last_opened_at, client_request_id, promotion_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (workspace_id, user_id, "project", "materialized", clean_name(name or folder.name),
             root_id, relative, str(self._private_dir(user_id, workspace_id)), stamp, stamp, stamp,
             client_request_id, promotion))
        row = self.row(user_id, workspace_id)
        self._initialise_state(self._view(row))
        return row

    def create_project(self, user_id: str, root_id: str, parent_relative: str, folder_name: str,
                       client_request_id: str | None = None) -> Dict:
        existing = self._by_request(user_id, client_request_id)
        if existing:
            return existing
        parent = self.root_path(user_id, root_id)
        parent_relative = paths.clean_relative(parent_relative or "", allow_empty=True)
        folder_name = clean_name(folder_name, folder=True)
        base = paths.resolve(parent, parent_relative, expect="dir") if parent_relative else parent
        target = base / folder_name
        if os.path.lexists(target):
            raise Conflict("A file or folder with that name already exists there.")
        os.mkdir(target, 0o755)
        relative = f"{parent_relative}/{folder_name}" if parent_relative else folder_name
        return self.open_project(user_id, root_id, relative, folder_name, client_request_id)

    def _reopen(self, row: Dict, folder: Path) -> None:
        self.store.execute("UPDATE coding_workspaces SET status = 'active', last_opened_at = ? WHERE workspace_id = ?",
                           (now(), row["workspace_id"]))
        self._initialise_state(self._view(row))

    # ------------------------------------------------------------------ state folders

    def _initialise_state(self, view: WorkspaceView) -> None:
        """Creates .atlas_coding idempotently, keeps it out of Git locally, and writes workspace.json."""
        if view.root is None and view.row["kind"] == "project":
            return
        state = view.state_dir
        for sub in ("code_base_analysis", "sessions", "staging", "tmp"):
            (state / sub).mkdir(parents=True, exist_ok=True)
        _owner_only(state)
        self._write_metadata(state, view.row, view.git)
        if view.root is not None and state.parent == view.root:
            self._exclude_from_git(view)

    def _write_metadata(self, state: Path, row: Dict, git: Dict | None = None) -> None:
        payload = {
            "schema_version": METADATA_VERSION,
            "workspace_id": row["workspace_id"],
            "display_name": row["display_name"],
            "created_at": row["created_at"],
            "last_opened_at": now(),
        }
        if git and git.get("has_git"):
            payload["git"] = {"branch": git.get("branch", ""), "head": git.get("head", "")}
        atomic_write(state / METADATA, json.dumps(payload, indent=2).encode())

    def _read_metadata(self, state: Path, warnings: List[str]) -> Dict | None:
        path = state / METADATA
        if not path.is_file() or path.is_symlink():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("schema_version") != METADATA_VERSION:
                raise ValueError("unsupported")
            return data
        except (OSError, ValueError):
            keep = state / f"{METADATA}.corrupt-{now().replace(':', '')[:15]}"
            try:
                os.replace(path, keep)
                warnings.append("The folder's workspace metadata was unreadable; it was kept aside for recovery.")
            except OSError:
                warnings.append("The folder's workspace metadata is unreadable.")
            return None

    def _exclude_from_git(self, view: WorkspaceView) -> None:
        git_dir = view.root / ".git"
        if not git_dir.is_dir() or git_dir.is_symlink():
            return
        exclude = git_dir / "info" / "exclude"
        try:
            existing = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
            if EXCLUDE_LINE in existing.splitlines():
                return
            exclude.parent.mkdir(exist_ok=True)
            text = existing + ("" if existing.endswith("\n") or not existing else "\n") + \
                "# Atlas coding: private per-user state\n" + EXCLUDE_LINE + "\n"
            atomic_write(exclude, text.encode())
        except OSError:
            view.warnings.append("Could not add .atlas_coding/ to the local Git exclude file.")

    # ------------------------------------------------------------------ lifecycle

    def refresh(self, user_id: str, workspace_id: str) -> WorkspaceView:
        view = self.view(user_id, workspace_id)
        if view.root is not None:
            self._initialise_state(view)
        self.touch(view.row)
        return self.view(user_id, workspace_id)

    def close(self, user_id: str, workspace_id: str) -> Dict:
        self.row(user_id, workspace_id)
        self.store.execute("UPDATE coding_workspaces SET status = 'closed', updated_at = ? WHERE workspace_id = ?",
                           (now(), workspace_id))
        return self.row(user_id, workspace_id)

    def promote(self, user_id: str, workspace_id: str, root_id: str, parent_relative: str, folder_name: str,
                expected_revision: int) -> Dict:
        """Standalone -> project: copy to staging beside the target, verify, rename, commit, then retire the old copy."""
        with self.lock(workspace_id):
            row = self.row(user_id, workspace_id)
            if row["kind"] != "standalone":
                raise Invalid("Only a standalone workspace can be saved as a project.")
            if expected_revision and int(row["revision"]) != expected_revision:
                raise Stale("The workspace changed since you looked at it; reload and try again.")
            if self.store.one("SELECT 1 FROM coding_runs WHERE workspace_id = ? AND status IN "
                              "('QUEUED','RETRIEVING','GENERATING')", (workspace_id,)):
                raise Conflict("Stop the running turn before saving the workspace as a project.")
            view = self.materialize(user_id, workspace_id)
            parent = self.root_path(user_id, root_id)
            parent_relative = paths.clean_relative(parent_relative or "", allow_empty=True)
            folder_name = clean_name(folder_name, folder=True)
            base = paths.resolve(parent, parent_relative, expect="dir") if parent_relative else parent
            target = base / folder_name
            if os.path.lexists(target) and (not target.is_dir() or target.is_symlink() or any(target.iterdir())):
                raise Conflict("That folder already exists and is not empty; choose another name.")
            relative = f"{parent_relative}/{folder_name}" if parent_relative else folder_name
            staging = base / f".atlas-promote-{workspace_id}"
            plan = {"stage": "copying", "staging": str(staging), "target": str(target), "root_id": root_id,
                    "relative_path": relative, "source": str(view.root)}
            self.store.execute("UPDATE coding_workspaces SET promotion_json = ?, state = 'promoting' "
                               "WHERE workspace_id = ?", (json.dumps(plan), workspace_id))
            try:
                shutil.rmtree(staging, ignore_errors=True)
                manifest = _copy_tree(view.root, staging)
                if _manifest(staging) != manifest:
                    raise Conflict("The copy could not be verified; nothing was moved.")
                if target.exists():
                    target.rmdir()
                os.replace(staging, target)
                with self.store.transaction():
                    self.store.execute(
                        "UPDATE coding_workspaces SET kind = 'project', state = 'materialized', root_id = ?, "
                        "relative_path = ?, revision = revision + 1, promotion_json = NULL, updated_at = ? "
                        "WHERE workspace_id = ?", (root_id, relative, now(), workspace_id))
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                self.store.execute("UPDATE coding_workspaces SET promotion_json = NULL, state = 'materialized' "
                                   "WHERE workspace_id = ?", (workspace_id,))
                raise
            shutil.rmtree(Path(row["private_dir"]) / "files", ignore_errors=True)
            promoted = self.view(user_id, workspace_id)
            self._initialise_state(promoted)
            return promoted.row

    def recover(self) -> List[str]:
        """Finishes or rolls back promotions interrupted by a restart; returns what it did."""
        done = []
        for row in self.store.all("SELECT * FROM coding_workspaces WHERE promotion_json IS NOT NULL"):
            plan = json.loads(row["promotion_json"])
            if "staging" not in plan:
                continue
            staging, target = Path(plan["staging"]), Path(plan["target"])
            source = Path(plan["source"])
            if target.is_dir() and not staging.exists() and (target / STATE_DIR / METADATA).exists():
                self.store.execute(
                    "UPDATE coding_workspaces SET kind = 'project', state = 'materialized', root_id = ?, "
                    "relative_path = ?, promotion_json = NULL, revision = revision + 1, updated_at = ? "
                    "WHERE workspace_id = ?", (plan["root_id"], plan["relative_path"], now(), row["workspace_id"]))
                shutil.rmtree(source, ignore_errors=True)
                done.append(f"completed promotion of {row['workspace_id']}")
            else:
                shutil.rmtree(staging, ignore_errors=True)
                self.store.execute("UPDATE coding_workspaces SET promotion_json = NULL, state = 'materialized' "
                                   "WHERE workspace_id = ?", (row["workspace_id"],))
                done.append(f"rolled back promotion of {row['workspace_id']}")
        for row in self.store.all("SELECT * FROM coding_workspaces WHERE state = 'promoting'"):
            self.store.execute("UPDATE coding_workspaces SET state = 'materialized' WHERE workspace_id = ?",
                               (row["workspace_id"],))
        return done

    def export(self, user_id: str, workspace_id: str) -> Dict:
        view = self.view(user_id, workspace_id)
        if view.root is None:
            raise NotFound("files")
        buffer = io.BytesIO()
        total, count, skipped = 0, 0, []
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for relative, info in paths.walk(view.root, max_entries=self.settings.max_index_files):
                if relative.startswith(f"{STATE_DIR}/") or paths.is_binary_name(relative):
                    if not relative.startswith(f"{STATE_DIR}/"):
                        skipped.append(relative)
                    continue
                if info.st_size > self.settings.max_file_bytes:
                    skipped.append(relative)
                    continue
                total += info.st_size
                if total > self.settings.max_export_bytes:
                    raise PayloadTooLarge("The workspace is larger than the export limit.")
                archive.writestr(relative, paths.read_bytes(view.root, relative, self.settings.max_file_bytes))
                count += 1
        name = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in view.row["display_name"])[:60] or "workspace"
        return {"filename": f"{name}.zip", "data": buffer.getvalue(), "files": count, "skipped": skipped[:200]}

    # ------------------------------------------------------------------ consent

    def consents(self, workspace_id: str) -> List[str]:
        return [r["provider"] for r in self.store.all(
            "SELECT provider FROM coding_consents WHERE workspace_id = ? ORDER BY provider", (workspace_id,))]

    def set_consent(self, user_id: str, workspace_id: str, provider: str, granted: bool) -> None:
        self.row(user_id, workspace_id)
        if granted:
            self.store.execute("INSERT OR REPLACE INTO coding_consents (workspace_id, user_id, provider, granted_at) "
                               "VALUES (?,?,?,?)", (workspace_id, user_id, provider, now()))
        else:
            self.store.execute("DELETE FROM coding_consents WHERE workspace_id = ? AND user_id = ? AND provider = ?",
                               (workspace_id, user_id, provider))


def atomic_write(path: Path, data: bytes, mode: int = 0o600) -> None:
    """For Atlas's own state files (never project files, which go through paths.write_atomic)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{new_id()[:8]}.tmp"
    with open(temporary, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(temporary, mode)
    portable.replace(temporary, path)
    portable.fsync_directory(path.parent)


def _owner_only(directory: Path) -> None:
    try:
        directory.chmod(0o700)
    except OSError:
        pass


def _copy_tree(source: Path, destination: Path) -> Dict[str, str]:
    """Copies regular files and folders only (links are skipped), returning relative path -> SHA-256."""
    manifest = {}
    for directory, folders, names in os.walk(source, followlinks=False):
        relative_dir = os.path.relpath(directory, source)
        target_dir = destination if relative_dir == "." else destination / relative_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        folders[:] = [f for f in folders if not os.path.islink(os.path.join(directory, f))]
        for name in names:
            path = os.path.join(directory, name)
            if os.path.islink(path) or not os.path.isfile(path):
                continue
            with open(path, "rb") as handle:
                data = handle.read()
            (target_dir / name).write_bytes(data)
            shutil.copymode(path, target_dir / name)
            key = name if relative_dir == "." else f"{Path(relative_dir).as_posix()}/{name}"
            manifest[key] = sha256_bytes(data)
    return manifest


def _manifest(root: Path) -> Dict[str, str]:
    manifest = {}
    for directory, _folders, names in os.walk(root, followlinks=False):
        relative_dir = os.path.relpath(directory, root)
        for name in names:
            path = os.path.join(directory, name)
            with open(path, "rb") as handle:
                key = name if relative_dir == "." else f"{Path(relative_dir).as_posix()}/{name}"
                manifest[key] = sha256_bytes(handle.read())
    return manifest
