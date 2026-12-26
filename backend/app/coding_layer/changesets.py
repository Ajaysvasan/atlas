"""CL-12: staged edits, their review diff, and applying, discarding or undoing them safely.

A proposal is validated against the backend's own record of what was read,
turned into post-images in the workspace's private staging folder, and shown
as a unified diff computed from the real preimages. Nothing reaches the
project until an explicit Apply names the reviewed revision. Apply rechecks
every base fingerprint first, keeps verified preimages, writes each file
atomically (temporary file + rename) under a durable journal, and on a crash
or partial failure rolls back what it can without touching files that have
since changed. Filesystem-wide atomicity is not claimed: each file is atomic.
"""

import difflib
import json
import os
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from coding_layer import paths
from coding_layer.common import new_id, now, sha256_bytes
from coding_layer.errors import Conflict, Invalid, NotFound, Stale
from coding_layer.settings import CodingSettings
from coding_layer.store import CodingStore
from coding_layer.tools import Overlay
from coding_layer.workspaces import WorkspaceManager, WorkspaceView, atomic_write
from config import get_logger

logger = get_logger(__name__)

OPERATIONS = ("create", "replace", "delete", "rename")
EDIT_FIELDS = {
    "create": ({"operation", "path", "content"}, {"source_ref"}),
    "replace": ({"operation", "path", "old_text", "new_text"}, {"source_ref"}),
    "delete": ({"operation", "path"}, {"source_ref"}),
    "rename": ({"operation", "path", "new_path"}, {"source_ref"}),
}
OPEN_STATES = ("pending", "conflict")


class EditRejected(Invalid):
    """A proposal that cannot be staged; the message is shown to the model so it can repair it."""


@dataclass
class StagedFile:
    path: str                          # the path on disk before (or the new file's path)
    operation: str                     # create, modify, delete, rename
    new_path: str = ""
    base_exists: bool = False
    base_sha: str = ""
    base_mode: int = 0
    base_text: str = ""                # decoded preimage, \n line endings
    eol: str = "\n"
    text: str | None = None            # current post-image (None = deleted)
    warnings: List[str] = field(default_factory=list)

    @property
    def final_path(self) -> str:
        return self.new_path or self.path


def _decode(data: bytes) -> Tuple[str, str]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise EditRejected("That file is not valid UTF-8, so it cannot be edited as text.") from None
    eol = "\r\n" if text.count("\r\n") > text.count("\n") / 2 and "\r\n" in text else "\n"
    return text.replace("\r\n", "\n"), eol


def _encode(text: str, eol: str) -> bytes:
    return (text.replace("\n", "\r\n") if eol == "\r\n" else text).encode("utf-8")


def unified_diff(before: str | None, after: str | None, path: str, new_path: str = "") -> Tuple[str, int, int]:
    a = [] if before is None else before.splitlines(keepends=True)
    b = [] if after is None else after.splitlines(keepends=True)
    if a and not a[-1].endswith("\n"):
        a[-1] += "\n\\ No newline at end of file\n"
    if b and not b[-1].endswith("\n"):
        b[-1] += "\n\\ No newline at end of file\n"
    lines = list(difflib.unified_diff(a, b, fromfile="/dev/null" if before is None else f"a/{path}",
                                      tofile="/dev/null" if after is None else f"b/{new_path or path}", n=3))
    additions = sum(1 for line in lines if line.startswith("+") and not line.startswith("+++"))
    deletions = sum(1 for line in lines if line.startswith("-") and not line.startswith("---"))
    return "".join(lines), additions, deletions


class ChangesetManager:
    def __init__(self, store: CodingStore, workspaces: WorkspaceManager, settings: CodingSettings) -> None:
        self.store = store
        self.workspaces = workspaces
        self.settings = settings

    # ------------------------------------------------------------------ reading

    def row(self, user_id: str, changeset_id: str) -> Dict:
        row = self.store.one("SELECT * FROM coding_changesets WHERE changeset_id = ? AND user_id = ?",
                             (changeset_id, user_id))
        if row is None:
            raise NotFound("changeset")
        return row

    def pending_for(self, session_id: str) -> Dict | None:
        return self.store.one("SELECT * FROM coding_changesets WHERE session_id = ? AND state IN ('pending','conflict') "
                              "ORDER BY updated_at DESC LIMIT 1", (session_id,))

    def count_pending(self, workspace_id: str) -> int:
        row = self.store.one("SELECT COUNT(*) AS n FROM coding_changesets WHERE workspace_id = ? AND "
                             "state IN ('pending','conflict')", (workspace_id,))
        return int(row["n"])

    def overlay(self, view: WorkspaceView, session_id: str) -> Overlay:
        row = self.pending_for(session_id)
        if row is None:
            return Overlay()
        manifest = json.loads(row["manifest_json"])
        files: Dict[str, str | None] = {}
        diffs = []
        for entry in manifest["files"]:
            post = self._blob(view, row, entry)
            if entry["operation"] == "rename":
                files[entry["path"]] = None
                files[entry["new_path"]] = post
            else:
                files[entry["path"]] = post
            diffs.append(entry["diff"])
        return Overlay(files, "".join(diffs))

    def _blob_dir(self, view: WorkspaceView, changeset_id: str) -> Path:
        return view.state_dir / "staging" / changeset_id

    def _blob(self, view: WorkspaceView, row: Dict, entry: Dict) -> str | None:
        if entry.get("blob") is None:
            return None
        return (self._blob_dir(view, row["changeset_id"]) / entry["blob"]).read_text(encoding="utf-8")

    def _pre_blob(self, view: WorkspaceView, row: Dict, entry: Dict) -> str | None:
        if not entry.get("base_exists"):
            return None
        return (self._blob_dir(view, row["changeset_id"]) / entry["pre"]).read_text(encoding="utf-8")

    # ------------------------------------------------------------------ staging

    def stage(self, user_id: str, view: WorkspaceView, session_id: str, run_id: str, summary: str,
              edits: List[Dict], read_hashes: Dict[str, str]) -> Dict:
        """Validates a proposal and stores it as a new changeset, or a new revision of the pending one."""
        if not isinstance(edits, list) or not edits:
            raise EditRejected("A proposal needs at least one edit.")
        if len(edits) > self.settings.max_edit_files * 3:
            raise EditRejected("Too many edits in one proposal; split the task.")
        pending = self.pending_for(session_id)
        files: Dict[str, StagedFile] = self._load_staged(view, pending) if pending else {}
        for number, edit in enumerate(edits, start=1):
            self._apply_edit(view, files, edit, number, read_hashes)
        changed = [f for f in files.values() if not (f.operation == "modify" and f.text == f.base_text)]
        if not changed:
            raise EditRejected("The proposal changes nothing.")
        if len({f.final_path for f in changed}) > self.settings.max_edit_files:
            raise EditRejected(f"A proposal may touch at most {self.settings.max_edit_files} files.")
        changeset_id = pending["changeset_id"] if pending else new_id()
        revision = int(pending["revision"]) + 1 if pending else 1
        blob_dir = self._blob_dir(view, changeset_id)
        entries, warnings = [], []
        for index, staged in enumerate(sorted(changed, key=lambda f: f.final_path)):
            before = staged.base_text if staged.base_exists else None
            diff, additions, deletions = unified_diff(before, staged.text, staged.path, staged.new_path)
            entry = {
                "path": staged.path, "operation": staged.operation, "new_path": staged.new_path,
                "base_exists": staged.base_exists, "base_sha": staged.base_sha, "base_mode": staged.base_mode,
                "eol": staged.eol, "additions": additions, "deletions": deletions, "diff": diff,
                "after_sha": sha256_bytes(_encode(staged.text, staged.eol)) if staged.text is not None else "",
                "blob": f"r{revision}-{index}.post" if staged.text is not None else None,
                "pre": f"r{revision}-{index}.pre" if staged.base_exists else None,
                "state": "pending", "warnings": staged.warnings,
            }
            if staged.text is not None:
                atomic_write(blob_dir / entry["blob"], staged.text.encode("utf-8"))
            if staged.base_exists:
                atomic_write(blob_dir / entry["pre"], staged.base_text.encode("utf-8"))
            if staged.operation == "delete":
                warnings.append(f"Deletes {staged.path}")
            warnings.extend(staged.warnings)
            entries.append(entry)
        manifest = json.dumps({"files": entries, "conflicts": []})
        stamp = now()
        summary = (summary or "Proposed changes").strip()[:2000]
        with self.store.transaction():
            if pending:
                self.store.execute(
                    "UPDATE coding_changesets SET revision = ?, state = 'pending', summary = ?, manifest_json = ?, "
                    "warnings_json = ?, run_id = ?, updated_at = ? WHERE changeset_id = ?",
                    (revision, summary, manifest, json.dumps(warnings), run_id, stamp, changeset_id))
            else:
                self.store.execute(
                    "INSERT INTO coding_changesets (changeset_id, user_id, session_id, workspace_id, revision, state, "
                    "summary, manifest_json, warnings_json, run_id, created_at, updated_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (changeset_id, user_id, session_id, view.workspace_id, revision, "pending", summary, manifest,
                     json.dumps(warnings), run_id, stamp, stamp))
        return self.row(user_id, changeset_id)

    def _load_staged(self, view: WorkspaceView, row: Dict) -> Dict[str, StagedFile]:
        """The pending proposal's files, keyed by their current path, keeping the original disk base."""
        files = {}
        for entry in json.loads(row["manifest_json"])["files"]:
            staged = StagedFile(
                path=entry["path"], operation=entry["operation"], new_path=entry.get("new_path", ""),
                base_exists=entry["base_exists"], base_sha=entry["base_sha"], base_mode=entry["base_mode"],
                base_text=self._pre_blob(view, row, entry) or "", eol=entry.get("eol", "\n"),
                text=self._blob(view, row, entry), warnings=list(entry.get("warnings", [])))
            files[staged.final_path] = staged
        return files

    def _disk(self, view: WorkspaceView, relative: str) -> StagedFile:
        if view.root is None:
            return StagedFile(relative, "create")
        try:
            target = paths.resolve(view.root, relative, expect="any")
        except NotFound:
            return StagedFile(relative, "create")
        if not os.path.lexists(target):
            return StagedFile(relative, "create")
        data = paths.read_bytes(view.root, relative, self.settings.max_file_bytes)
        text, eol = _decode(data)
        mode = stat.S_IMODE(os.lstat(target).st_mode)
        return StagedFile(relative, "modify", base_exists=True, base_sha=sha256_bytes(data), base_mode=mode,
                          base_text=text, eol=eol, text=text)

    def _apply_edit(self, view: WorkspaceView, files: Dict[str, StagedFile], edit: Dict, number: int,
                    read_hashes: Dict[str, str]) -> None:
        where = f"Edit {number}"
        if not isinstance(edit, dict):
            raise EditRejected(f"{where} is not an object.")
        operation = edit.get("operation")
        if operation not in OPERATIONS:
            raise EditRejected(f"{where}: operation must be one of {', '.join(OPERATIONS)}.")
        required, optional = EDIT_FIELDS[operation]
        unknown = set(edit) - required - optional
        missing = required - set(edit)
        if unknown or missing:
            raise EditRejected(f"{where} ({operation}): unknown fields {sorted(unknown)}, missing {sorted(missing)}.")
        for key in required | (optional & set(edit)):
            if key != "operation" and not isinstance(edit[key], str):
                raise EditRejected(f"{where}: {key} must be a string.")
        path = paths.clean_relative(edit["path"])
        if paths.write_protected(path) or paths.is_excluded(path):
            raise EditRejected(f"{where}: {path} is protected (Git internals, Atlas state, policy or secrets).")
        current = files.get(path)
        if current is None:
            if any(f.path == path and f.new_path for f in files.values()):
                raise EditRejected(f"{where}: {path} was renamed earlier in this proposal; use its new path.")
            current = self._disk(view, path)
        exists = current.text is not None and (current.base_exists or current.operation == "create" and path in files)
        if operation == "create":
            if exists:
                raise EditRejected(f"{where}: {path} already exists; use replace to change it.")
            content = edit["content"]
            if len(content.encode("utf-8")) > self.settings.max_new_file_bytes:
                raise EditRejected(f"{where}: the new file is larger than {self.settings.max_new_file_bytes} bytes.")
            if current.base_exists:
                current.operation, current.text = "modify", content.replace("\r\n", "\n")
            else:
                current = StagedFile(path, "create", text=content.replace("\r\n", "\n"))
            files[path] = current
            return
        if not exists:
            raise EditRejected(f"{where}: {path} does not exist.")
        if current.base_exists and current.operation not in ("create",) and path not in files:
            seen = read_hashes.get(path)
            if seen is None:
                raise EditRejected(f"{where}: read {path} before changing it.")
            if seen != current.base_sha:
                raise EditRejected(f"{where}: {path} changed after it was read; read it again.")
        if operation == "replace":
            old, new = edit["old_text"].replace("\r\n", "\n"), edit["new_text"].replace("\r\n", "\n")
            if not old:
                raise EditRejected(f"{where}: old_text is empty; quote the exact text to replace.")
            count = current.text.count(old)
            if count == 0:
                raise EditRejected(f"{where}: old_text was not found in {path}. Copy it exactly from the file "
                                   "(without line numbers).")
            if count > 1:
                raise EditRejected(f"{where}: old_text occurs {count} times in {path}; include more surrounding "
                                   "lines so it is unique.")
            current.text = current.text.replace(old, new, 1)
            if current.operation not in ("create", "rename"):
                current.operation = "modify"
        elif operation == "delete":
            if current.operation == "create":
                del files[path]
                return
            current.operation, current.text = "delete", None
        else:
            target = paths.clean_relative(edit["new_path"])
            if target == path:
                raise EditRejected(f"{where}: new_path is the same as path.")
            if paths.write_protected(target) or paths.is_excluded(target):
                raise EditRejected(f"{where}: {target} is protected.")
            if target in files and files[target].text is not None or (
                    view.root is not None and os.path.lexists(paths.resolve(view.root, target, expect="any"))):
                raise EditRejected(f"{where}: {target} already exists.")
            files.pop(path, None)
            if current.operation == "create":
                current.path = target
                files[target] = current
                return
            current.new_path, current.operation = target, "rename"
            files[target] = current
            return
        files[path] = current

    # ------------------------------------------------------------------ review actions

    def discard(self, user_id: str, changeset_id: str, revision: int) -> Dict:
        row = self.row(user_id, changeset_id)
        if row["state"] == "discarded":
            return row
        if row["state"] not in OPEN_STATES:
            raise Conflict("Only a pending proposal can be discarded.")
        if revision and int(row["revision"]) != revision:
            raise Stale("The proposal was revised; review the latest version.")
        self._set_state(row, "discarded", file_state="discarded")
        try:
            view = self.workspaces.view(user_id, row["workspace_id"])
            shutil.rmtree(self._blob_dir(view, changeset_id), ignore_errors=True)
        except NotFound:
            pass
        return self.row(user_id, changeset_id)

    def apply(self, user_id: str, changeset_id: str, revision: int) -> Dict:
        row = self.row(user_id, changeset_id)
        with self.workspaces.lock(row["workspace_id"]):
            row = self.row(user_id, changeset_id)
            if row["state"] == "applied" and int(row["revision"]) == revision:
                return row
            if row["state"] not in OPEN_STATES:
                raise Conflict(f"This proposal is {row['state']} and cannot be applied.")
            if int(row["revision"]) != revision:
                raise Stale("The proposal was revised after you reviewed it; review the latest version.")
            view = self.workspaces.view(user_id, row["workspace_id"])
            if view.root is None:
                if view.row["kind"] == "standalone":
                    view = self.workspaces.materialize(user_id, row["workspace_id"])
                else:
                    raise Conflict("The project folder is not accessible, so nothing was changed.")
            manifest = json.loads(row["manifest_json"])
            conflicts = self._conflicts(view, manifest["files"])
            if conflicts:
                manifest["conflicts"] = conflicts
                for entry in manifest["files"]:
                    entry["state"] = "conflict" if entry["path"] in conflicts or entry.get("new_path") in conflicts \
                        else entry["state"]
                self._save(row, "conflict", manifest)
                return self.row(user_id, changeset_id)
            return self._run_journal(user_id, view, row, manifest, direction="apply")

    def undo(self, user_id: str, changeset_id: str, revision: int) -> Dict:
        row = self.row(user_id, changeset_id)
        with self.workspaces.lock(row["workspace_id"]):
            row = self.row(user_id, changeset_id)
            if row["state"] == "undone":
                return row
            if row["state"] != "applied":
                raise Conflict("Only an applied proposal can be undone.")
            if revision and int(row["revision"]) != revision:
                raise Stale("That is not the applied revision.")
            view = self.workspaces.view(user_id, row["workspace_id"])
            if view.root is None:
                raise Conflict("The project folder is not accessible, so nothing was changed.")
            manifest = json.loads(row["manifest_json"])
            changed = []
            for entry in manifest["files"]:
                final = entry.get("new_path") or entry["path"]
                if entry["operation"] == "delete":
                    if os.path.lexists(view.root / entry["path"]):
                        changed.append(entry["path"])
                elif self._sha(view, final) != entry["after_sha"]:
                    changed.append(final)
                if entry["operation"] == "rename" and os.path.lexists(view.root / entry["path"]):
                    changed.append(entry["path"])
            if changed:
                raise Conflict("Undo is not safe: these files changed after the proposal was applied: "
                               + ", ".join(sorted(set(changed))[:10]))
            return self._run_journal(user_id, view, row, manifest, direction="undo")

    def can_undo(self, user_id: str, row: Dict) -> bool:
        if row["state"] != "applied":
            return False
        try:
            view = self.workspaces.view(user_id, row["workspace_id"])
        except NotFound:
            return False
        if view.root is None:
            return False
        for entry in json.loads(row["manifest_json"])["files"]:
            if entry["operation"] == "delete":
                if os.path.lexists(view.root / entry["path"]):
                    return False
            elif self._sha(view, entry.get("new_path") or entry["path"]) != entry["after_sha"]:
                return False
        return True

    # ------------------------------------------------------------------ journal

    def _sha(self, view: WorkspaceView, relative: str) -> str | None:
        try:
            target = paths.resolve(view.root, relative, expect="any")
            if not os.path.lexists(target):
                return None
            return sha256_bytes(paths.read_bytes(view.root, relative, self.settings.max_file_bytes))
        except Exception:
            return "unreadable"

    def _conflicts(self, view: WorkspaceView, entries: List[Dict]) -> List[str]:
        conflicts = []
        for entry in entries:
            current = self._sha(view, entry["path"])
            if entry["base_exists"]:
                if current != entry["base_sha"]:
                    conflicts.append(entry["path"])
            elif current is not None:
                conflicts.append(entry["path"])
            if entry["operation"] == "rename" and self._sha(view, entry["new_path"]) is not None:
                conflicts.append(entry["new_path"])
        return conflicts

    def _steps(self, view: WorkspaceView, row: Dict, entries: List[Dict], direction: str) -> List[Dict]:
        """Each file write as (path, bytes or None to remove, the sha expected before, the sha after)."""
        steps = []
        for entry in entries:
            pre = self._pre_blob(view, row, entry)
            post = self._blob(view, row, entry)
            pre_bytes = _encode(pre, entry["eol"]) if pre is not None else None
            post_bytes = _encode(post, entry["eol"]) if post is not None else None
            mode = entry["base_mode"] or None
            if entry["operation"] == "rename":
                pairs = [(entry["new_path"], None, post_bytes), (entry["path"], pre_bytes, None)]
            else:
                pairs = [(entry["path"], pre_bytes, post_bytes)]
            for relative, before, after in pairs:
                if direction == "undo":
                    before, after = after, before
                steps.append({"path": relative, "before": None if before is None else sha256_bytes(before),
                              "after": None if after is None else sha256_bytes(after), "mode": mode,
                              "data": after, "restore": before, "done": False})
        return steps

    def _run_journal(self, user_id: str, view: WorkspaceView, row: Dict, manifest: Dict, direction: str) -> Dict:
        steps = self._steps(view, row, manifest["files"], direction)
        backup = view.state_dir / "sessions" / row["session_id"] / "snapshots" / row["changeset_id"]
        backup.mkdir(parents=True, exist_ok=True)
        for index, step in enumerate(steps):
            if step["restore"] is not None:
                atomic_write(backup / f"{direction}-{index}.before", step["restore"])
        record = [{k: v for k, v in s.items() if k not in ("data", "restore")} for s in steps]
        self._journal(row, direction + "ing", record)
        failed = None
        for index, step in enumerate(steps):
            try:
                if step["data"] is None:
                    if os.path.lexists(view.root / step["path"]):
                        paths.remove_file(view.root, step["path"])
                else:
                    paths.write_atomic(view.root, step["path"], step["data"], mode=step["mode"])
                record[index]["done"] = True
                self._journal(row, direction + "ing", record)
            except Exception as error:
                logger.warning("Writing a staged file failed (%s); rolling back", error.__class__.__name__)
                failed = step["path"]
                break
        if failed is None:
            new_state = "applied" if direction == "apply" else "undone"
            for entry in manifest["files"]:
                entry["state"] = new_state
            manifest["conflicts"] = []
            self._save(row, new_state, manifest, applied=direction == "apply")
            self._journal(row, new_state, record)
            self._after_write(view, steps)
            return self.row(user_id, row["changeset_id"])
        leftover = self._rollback(view, steps, record, backup, direction)
        manifest["conflicts"] = leftover
        state = "partially_applied" if leftover else ("pending" if direction == "apply" else "applied")
        self._save(row, state, manifest)
        self._journal(row, "rolled_back" if not leftover else "partial", record)
        self._after_write(view, steps)
        detail = f"Writing {failed} failed. " + (
            "The other files were restored." if not leftover else
            "These files could not be restored automatically: " + ", ".join(leftover))
        raise Conflict(detail)

    def _rollback(self, view: WorkspaceView, steps: List[Dict], record: List[Dict], backup: Path,
                  direction: str) -> List[str]:
        leftover = []
        for index in range(len(steps) - 1, -1, -1):
            step = steps[index]
            if not record[index]["done"]:
                continue
            if self._sha(view, step["path"]) != step["after"]:
                leftover.append(step["path"])
                continue
            try:
                if step["restore"] is None:
                    paths.remove_file(view.root, step["path"])
                else:
                    paths.write_atomic(view.root, step["path"], (backup / f"{direction}-{index}.before").read_bytes(),
                                       mode=step["mode"])
                record[index]["done"] = False
            except Exception:
                leftover.append(step["path"])
        return leftover

    def _after_write(self, view: WorkspaceView, steps: List[Dict]) -> None:
        self.workspaces.bump_revision(view.workspace_id)
        try:
            from coding_layer.repository import RepositoryIndex

            RepositoryIndex(view.root, view.state_dir, self.settings.max_index_files,
                            self.settings.max_file_bytes).update_paths(sorted({s["path"] for s in steps}))
        except Exception as error:
            logger.warning("Index update after a write failed: %s", error.__class__.__name__)

    def _journal(self, row: Dict, state: str, record: List[Dict]) -> None:
        self.store.execute(
            "INSERT INTO coding_journal (changeset_id, revision, state, entries_json, updated_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT (changeset_id) DO UPDATE SET revision = excluded.revision, state = excluded.state, "
            "entries_json = excluded.entries_json, updated_at = excluded.updated_at",
            (row["changeset_id"], row["revision"], state, json.dumps(record), now()))

    def _save(self, row: Dict, state: str, manifest: Dict, applied: bool = False) -> None:
        self.store.execute(
            "UPDATE coding_changesets SET state = ?, manifest_json = ?, updated_at = ?, "
            "applied_at = CASE WHEN ? THEN ? ELSE applied_at END WHERE changeset_id = ?",
            (state, json.dumps(manifest), now(), 1 if applied else 0, now(), row["changeset_id"]))

    def _set_state(self, row: Dict, state: str, file_state: str) -> None:
        manifest = json.loads(row["manifest_json"])
        for entry in manifest["files"]:
            entry["state"] = file_state
        self._save(row, state, manifest)

    def recover(self) -> List[str]:
        """Rolls back writes a crash interrupted, file by file, never touching files that changed since."""
        report = []
        for journal in self.store.all("SELECT * FROM coding_journal WHERE state IN ('applying', 'undoing')"):
            row = self.store.one("SELECT * FROM coding_changesets WHERE changeset_id = ?", (journal["changeset_id"],))
            if row is None:
                continue
            direction = "apply" if journal["state"] == "applying" else "undo"
            try:
                view = self.workspaces.view(row["user_id"], row["workspace_id"])
            except NotFound:
                continue
            if view.root is None:
                report.append(f"{row['changeset_id']}: project folder unavailable; recovery postponed")
                continue
            manifest = json.loads(row["manifest_json"])
            steps = self._steps(view, row, manifest["files"], direction)
            record = json.loads(journal["entries_json"])
            for index, step in enumerate(steps):
                record[index]["done"] = self._sha(view, step["path"]) == step["after"] and step["after"] != step["before"]
            backup = view.state_dir / "sessions" / row["session_id"] / "snapshots" / row["changeset_id"]
            leftover = self._rollback(view, steps, record, backup, direction)
            manifest["conflicts"] = leftover
            state = "partially_applied" if leftover else ("pending" if direction == "apply" else "applied")
            self._save(row, state, manifest)
            self._journal(row, "recovered", record)
            report.append(f"{row['changeset_id']}: {state}")
        return report
