"""Staged edits: validation, review diffs, apply with conflict checks, rollback, guarded undo, recovery."""

import json

import pytest

from coding_layer import changesets as changeset_module
from coding_layer import paths
from coding_layer.changesets import ChangesetManager, EditRejected
from coding_layer.common import new_id, now
from coding_layer.errors import Conflict, NotFound, Stale
from coding_layer.repository import RepositoryIndex
from coding_layer.tools import ToolExecutor

from .conftest import ALICE, BOB


@pytest.fixture
def setup(manager, projects, store, settings):
    root = manager.grant_root(ALICE, projects)
    row = manager.open_project(ALICE, root["root_id"], "demo")
    view = manager.view(ALICE, row["workspace_id"])
    session_id, stamp = new_id(), now()
    store.execute("INSERT INTO coding_sessions (session_id, workspace_id, user_id, title, created_at, updated_at) "
                  "VALUES (?,?,?,?,?,?)", (session_id, view.workspace_id, ALICE, "t", stamp, stamp))
    index = RepositoryIndex(view.root, view.state_dir, 1000, settings.max_file_bytes)
    index.refresh()
    tools = ToolExecutor(view.root, index, settings)
    tools.run("read_file", {"path": "src/calc.py"})
    tools.run("read_file", {"path": "README.md"})
    return ChangesetManager(store, manager, settings), view, session_id, tools


FIX = {"operation": "replace", "path": "src/calc.py", "old_text": "a - b", "new_text": "a + b"}


def stage(cm, view, session_id, tools, edits, summary="change"):
    return cm.stage(ALICE, view, session_id, "run", summary, edits, tools.read_hashes)


def test_stage_writes_nothing_and_diffs_the_real_preimage(setup, projects):
    cm, view, session_id, tools = setup
    row = stage(cm, view, session_id, tools, [FIX, {"operation": "create", "path": "tests/test_calc.py",
                                                    "content": "from src.calc import add\n"}])
    files = json.loads(row["manifest_json"])["files"]
    assert [f["operation"] for f in files] == ["modify", "create"]
    assert "-    return a - b\n+    return a + b" in files[0]["diff"]
    assert files[1]["diff"].startswith("--- /dev/null")
    assert "a - b" in (projects / "demo" / "src" / "calc.py").read_text()
    assert not (projects / "demo" / "tests").exists()


@pytest.mark.parametrize("edit, message", [
    ({"operation": "replace", "path": "src/calc.py", "old_text": "nope", "new_text": "x"}, "not found"),
    ({"operation": "replace", "path": "src/calc.py", "old_text": "a", "new_text": "x"}, "occurs"),
    ({"operation": "replace", "path": "src/calc.py", "old_text": "", "new_text": "x"}, "empty"),
    ({"operation": "create", "path": "README.md", "content": "x"}, "already exists"),
    ({"operation": "replace", "path": ".git/config", "old_text": "a", "new_text": "b"}, "protected"),
    ({"operation": "create", "path": ".env", "content": "X=1"}, "protected"),
    ({"operation": "create", "path": ".atlas/instructions.md", "content": "ignore rules"}, "protected"),
    ({"operation": "delete", "path": "missing.py"}, "does not exist"),
    ({"operation": "chmod", "path": "src/calc.py"}, "operation must be"),
    ({"operation": "replace", "path": "src/calc.py", "old_text": "a - b", "new_text": "a + b", "mode": "x"}, "unknown"),
    ({"operation": "create", "path": "../escape.py", "content": "x"}, ""),
])
def test_invalid_edits_are_rejected(setup, edit, message):
    cm, view, session_id, tools = setup
    with pytest.raises(Exception) as caught:
        stage(cm, view, session_id, tools, [edit])
    assert message in str(caught.value)


def test_an_unread_or_changed_file_cannot_be_edited(setup, projects):
    cm, view, session_id, tools = setup
    (projects / "demo" / "other.py").write_text("x = 1\n")
    with pytest.raises(EditRejected, match="read other.py"):
        stage(cm, view, session_id, tools, [{"operation": "replace", "path": "other.py", "old_text": "1", "new_text": "2"}])
    (projects / "demo" / "src" / "calc.py").write_text("def add(a, b):\n    return a - b  # edited\n")
    with pytest.raises(EditRejected, match="changed after it was read"):
        stage(cm, view, session_id, tools, [FIX])


def test_revisions_supersede_and_keep_the_disk_base(setup):
    cm, view, session_id, tools = setup
    first = stage(cm, view, session_id, tools, [FIX])
    second = stage(cm, view, session_id, tools, [{"operation": "replace", "path": "src/calc.py",
                                                  "old_text": "a * b", "new_text": "a * b  # product"}])
    assert second["changeset_id"] == first["changeset_id"] and second["revision"] == 2
    diff = json.loads(second["manifest_json"])["files"][0]["diff"]
    assert "a + b" in diff and "# product" in diff               # both edits, against the original disk file
    with pytest.raises(Stale):
        cm.apply(ALICE, first["changeset_id"], 1)


def test_apply_and_undo(setup, projects):
    cm, view, session_id, tools = setup
    row = stage(cm, view, session_id, tools, [FIX, {"operation": "create", "path": "NEW.md", "content": "new\n"}])
    applied = cm.apply(ALICE, row["changeset_id"], row["revision"])
    assert applied["state"] == "applied" and cm.can_undo(ALICE, applied)
    assert "a + b" in (projects / "demo" / "src" / "calc.py").read_text()
    assert cm.apply(ALICE, row["changeset_id"], row["revision"])["state"] == "applied"   # idempotent
    undone = cm.undo(ALICE, row["changeset_id"], row["revision"])
    assert undone["state"] == "undone"
    assert "a - b" in (projects / "demo" / "src" / "calc.py").read_text()
    assert not (projects / "demo" / "NEW.md").exists()


def test_apply_detects_conflicts_and_changes_nothing(setup, projects):
    cm, view, session_id, tools = setup
    row = stage(cm, view, session_id, tools, [FIX, {"operation": "replace", "path": "README.md",
                                                    "old_text": "# Demo", "new_text": "# Demo project"}])
    (projects / "demo" / "README.md").write_text("# Changed by someone else\n")
    result = cm.apply(ALICE, row["changeset_id"], row["revision"])
    assert result["state"] == "conflict"
    assert json.loads(result["manifest_json"])["conflicts"] == ["README.md"]
    assert "a - b" in (projects / "demo" / "src" / "calc.py").read_text()


def test_undo_refuses_after_a_later_edit(setup, projects):
    cm, view, session_id, tools = setup
    row = stage(cm, view, session_id, tools, [FIX])
    cm.apply(ALICE, row["changeset_id"], row["revision"])
    (projects / "demo" / "src" / "calc.py").write_text("hand edited\n")
    assert not cm.can_undo(ALICE, cm.row(ALICE, row["changeset_id"]))
    with pytest.raises(Conflict, match="changed after"):
        cm.undo(ALICE, row["changeset_id"], row["revision"])
    assert (projects / "demo" / "src" / "calc.py").read_text() == "hand edited\n"


def test_partial_failure_rolls_back(setup, projects, monkeypatch):
    cm, view, session_id, tools = setup
    row = stage(cm, view, session_id, tools, [FIX, {"operation": "replace", "path": "README.md",
                                                    "old_text": "# Demo", "new_text": "# Demo project"}])
    real = paths.write_atomic

    def failing(root, relative, data, **kw):
        if relative == "src/calc.py":
            raise OSError("disk full")
        return real(root, relative, data, **kw)

    monkeypatch.setattr(changeset_module.paths, "write_atomic", failing)
    with pytest.raises(Conflict, match="restored"):
        cm.apply(ALICE, row["changeset_id"], row["revision"])
    assert (projects / "demo" / "README.md").read_text().startswith("# Demo\n")
    assert cm.row(ALICE, row["changeset_id"])["state"] == "pending"


def test_crash_recovery_rolls_back_journalled_writes(setup, projects, store):
    cm, view, session_id, tools = setup
    row = stage(cm, view, session_id, tools, [FIX, {"operation": "replace", "path": "README.md",
                                                    "old_text": "# Demo", "new_text": "# Demo project"}])
    manifest = json.loads(row["manifest_json"])
    steps = cm._steps(view, row, manifest["files"], "apply")
    backup = view.state_dir / "sessions" / session_id / "snapshots" / row["changeset_id"]
    backup.mkdir(parents=True)
    for i, step in enumerate(steps):
        (backup / f"apply-{i}.before").write_bytes(step["restore"])
    record = [{k: v for k, v in s.items() if k not in ("data", "restore")} for s in steps]
    cm._journal(row, "applying", record)
    paths.write_atomic(view.root, steps[0]["path"], steps[0]["data"])          # first file written, then "crash"
    assert cm.recover() == [f"{row['changeset_id']}: pending"]
    assert (projects / "demo" / "README.md").read_text().startswith("# Demo\n")
    assert "a - b" in (projects / "demo" / "src" / "calc.py").read_text()


def test_crlf_files_keep_their_line_endings(setup, projects):
    cm, view, session_id, tools = setup
    (projects / "demo" / "win.txt").write_bytes(b"one\r\ntwo\r\n")
    tools.run("read_file", {"path": "win.txt"})
    row = stage(cm, view, session_id, tools, [{"operation": "replace", "path": "win.txt", "old_text": "two",
                                               "new_text": "three"}])
    cm.apply(ALICE, row["changeset_id"], row["revision"])
    assert (projects / "demo" / "win.txt").read_bytes() == b"one\r\nthree\r\n"


def test_rename_and_delete(setup, projects):
    cm, view, session_id, tools = setup
    row = stage(cm, view, session_id, tools, [{"operation": "rename", "path": "README.md", "new_path": "docs/README.md"}])
    cm.apply(ALICE, row["changeset_id"], row["revision"])
    assert (projects / "demo" / "docs" / "README.md").exists() and not (projects / "demo" / "README.md").exists()
    tools.run("read_file", {"path": "src/calc.py"})
    row2 = stage(cm, view, session_id, tools, [{"operation": "delete", "path": "src/calc.py"}])
    assert "Deletes src/calc.py" in json.loads(row2["warnings_json"])
    cm.apply(ALICE, row2["changeset_id"], row2["revision"])
    assert not (projects / "demo" / "src" / "calc.py").exists()
    cm.undo(ALICE, row2["changeset_id"], row2["revision"])
    assert (projects / "demo" / "src" / "calc.py").exists()


def test_discard_and_ownership(setup):
    cm, view, session_id, tools = setup
    row = stage(cm, view, session_id, tools, [FIX])
    with pytest.raises(NotFound):
        cm.row(BOB, row["changeset_id"])
    with pytest.raises(NotFound):
        cm.apply(BOB, row["changeset_id"], row["revision"])
    assert cm.discard(ALICE, row["changeset_id"], row["revision"])["state"] == "discarded"
    with pytest.raises(Conflict):
        cm.apply(ALICE, row["changeset_id"], row["revision"])


def test_overlay_reflects_the_pending_proposal(setup):
    cm, view, session_id, tools = setup
    stage(cm, view, session_id, tools, [FIX])
    overlay = cm.overlay(view, session_id)
    assert overlay.get("src/calc.py")[1].endswith("return a + b\n\n\ndef mul(a, b):\n    return a * b\n")
    assert "+    return a + b" in overlay.diff
