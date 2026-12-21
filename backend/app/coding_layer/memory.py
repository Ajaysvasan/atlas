"""CL-03 / CL-13: a conversation's durable working memory, written only from recorded facts.

current_work.md and changes.json are regenerated from coding.db after every
outcome, so a model's prose can never claim that something was applied or
tested: application comes from the changeset state, and validation is always
"not executed" because Atlas never runs proposed code. Snapshots keep a
concise summary and references (revisions, changesets, Git hints); they are
not backups, and restoring files uses the changeset preimages instead.
"""

import json
from typing import Dict, List

from coding_layer.common import new_id, now
from coding_layer.errors import NotFound
from coding_layer.store import CodingStore
from coding_layer.workspaces import WorkspaceView, atomic_write

MAX_CURRENT_WORK_CHARS = 6000
VALIDATION = "Not executed. Atlas does not run, build or test proposed code; nothing here has been verified by execution."


class SessionMemory:
    def __init__(self, store: CodingStore) -> None:
        self.store = store

    def session_dir(self, view: WorkspaceView, session_id: str):
        return view.state_dir / "sessions" / session_id

    def refresh(self, view: WorkspaceView, session: Dict) -> str:
        """Rewrites current_work.md and changes.json for one conversation; returns the Markdown."""
        session_id = session["session_id"]
        history = self.store.all("SELECT * FROM coding_history WHERE session_id = ? ORDER BY created_at, history_id",
                                 (session_id,))
        changesets = self.store.all("SELECT * FROM coding_changesets WHERE session_id = ? ORDER BY created_at",
                                    (session_id,))
        text = render_current_work(view, session, history, changesets)
        directory = self.session_dir(view, session_id)
        if view.state_dir.parent.exists():
            atomic_write(directory / "current_work.md", text.encode("utf-8"))
            atomic_write(directory / "changes.json", json.dumps(changes(changesets), indent=2, sort_keys=True).encode())
        return text

    def read(self, view: WorkspaceView, session_id: str) -> str:
        try:
            return (self.session_dir(view, session_id) / "current_work.md").read_text(encoding="utf-8")[:MAX_CURRENT_WORK_CHARS]
        except OSError:
            return ""

    def snapshot(self, view: WorkspaceView, session: Dict, label: str, reason: str) -> Dict:
        text = self.refresh(view, session)
        snapshot_id = new_id()
        refs = {"workspace_revision": view.revision, "reason": reason,
                "git": {k: view.git.get(k, "") for k in ("branch", "head")},
                "changesets": [{"changeset_id": c["changeset_id"], "revision": c["revision"], "state": c["state"]}
                               for c in self.store.all("SELECT changeset_id, revision, state FROM coding_changesets "
                                                       "WHERE session_id = ?", (session["session_id"],))]}
        summary = text[:1500]
        stamp = now()
        self.store.execute(
            "INSERT INTO coding_snapshots (snapshot_id, user_id, session_id, label, summary, refs_json, created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (snapshot_id, session["user_id"], session["session_id"], (label or reason)[:120], summary,
             json.dumps(refs, sort_keys=True), stamp))
        if view.state_dir.parent.exists():
            body = f"# Snapshot: {(label or reason)[:120]}\n\nTaken {stamp} ({reason}).\n\n```json\n" + \
                json.dumps(refs, indent=2, sort_keys=True) + "\n```\n\n" + text
            atomic_write(self.session_dir(view, session["session_id"]) / "snapshots" / f"{snapshot_id}.md",
                         body.encode("utf-8"))
        return self.store.one("SELECT * FROM coding_snapshots WHERE snapshot_id = ?", (snapshot_id,))

    def latest_snapshot(self, session_id: str) -> Dict | None:
        return self.store.one("SELECT * FROM coding_snapshots WHERE session_id = ? ORDER BY created_at DESC LIMIT 1",
                              (session_id,))

    def require_session(self, user_id: str, session_id: str) -> Dict:
        row = self.store.one("SELECT * FROM coding_sessions WHERE session_id = ? AND user_id = ?",
                             (session_id, user_id))
        if row is None:
            raise NotFound("coding conversation")
        return row


def changes(changesets: List[Dict]) -> List[Dict]:
    out = []
    for row in changesets:
        manifest = json.loads(row["manifest_json"])
        out.append({
            "changeset_id": row["changeset_id"], "revision": row["revision"], "status": row["state"],
            "run_id": row["run_id"], "updated_at": row["updated_at"],
            "files": [{"path": e["path"], "new_path": e.get("new_path", ""), "operation": e["operation"],
                       "before_sha256": e["base_sha"], "after_sha256": e["after_sha"]} for e in manifest["files"]],
        })
    return out


def render_current_work(view: WorkspaceView, session: Dict, history: List[Dict], changesets: List[Dict]) -> str:
    first = next((h["request"] for h in history), "")
    latest = history[-1] if history else None
    git = view.git
    lines = ["# Current work", "", f"Conversation: {session['title']}", ""]
    lines.append("## Objective")
    lines.append(_clip(first or "(no request yet)", 600))
    if latest and latest["request"] != first:
        lines.append("")
        lines.append("Latest request: " + _clip(latest["request"], 400))
    lines.append("")
    lines.append("## Base")
    base = f"Workspace revision {view.revision}"
    if git.get("has_git"):
        base += f"; Git {'detached at ' + git.get('head', '')[:12] if git.get('detached') else git.get('branch', '')}"
        if git.get("head") and not git.get("detached"):
            base += f" @ {git['head'][:12]}"
    lines.append(base)
    lines.append("")
    applied = [c for c in changesets if c["state"] == "applied"]
    pending = [c for c in changesets if c["state"] in ("pending", "conflict", "partially_applied")]
    lines.append("## Completed (recorded outcomes)")
    if applied:
        for row in applied[-10:]:
            lines.append(f"- Applied {row['summary'][:160]} ({', '.join(_files(row))}) at {row['applied_at'] or row['updated_at']}")
    else:
        lines.append("- Nothing applied yet.")
    lines.append("")
    lines.append("## Pending")
    if pending:
        for row in pending:
            lines.append(f"- Proposal {row['changeset_id'][:8]} revision {row['revision']} is {row['state']}: "
                         f"{', '.join(_files(row))}")
    else:
        lines.append("- No proposal awaiting review.")
    lines.append("")
    touched = []
    for row in history[-12:]:
        for path in json.loads(row["files_json"] or "[]"):
            if path not in touched:
                touched.append(path)
    lines.append("## Relevant paths")
    lines.extend(f"- {p}" for p in touched[-25:]) if touched else lines.append("- (none yet)")
    lines.append("")
    lines.append("## Unresolved")
    problems = [h for h in history[-8:] if h["status"] in ("failed", "interrupted", "cancelled")]
    conflicts = [c for c in changesets if c["state"] in ("conflict", "partially_applied")]
    if problems or conflicts:
        for row in problems:
            lines.append(f"- A turn ended {row['status']}" + (f" ({row['error_code']})" if row["error_code"] else ""))
        for row in conflicts:
            lines.append(f"- Proposal {row['changeset_id'][:8]} is {row['state']}; files changed on disk.")
    else:
        lines.append("- None recorded.")
    lines.append("")
    lines.append("## Next actions")
    if pending:
        lines.append("- Review the pending proposal: apply, discard or ask for a revision.")
    elif latest and latest["status"] in ("failed", "interrupted", "cancelled"):
        lines.append("- Retry or rephrase the last request.")
    else:
        lines.append("- Continue with the next request.")
    lines.append("")
    if latest and latest["response"]:
        lines.append("## Last assistant summary (unverified prose)")
        lines.append(_clip(latest["response"], 700))
        lines.append("")
    lines.append("## Validation")
    lines.append(VALIDATION)
    text = "\n".join(lines) + "\n"
    return text[:MAX_CURRENT_WORK_CHARS]


def _files(row: Dict) -> List[str]:
    manifest = json.loads(row["manifest_json"])
    return [e.get("new_path") or e["path"] for e in manifest["files"]][:8]


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
