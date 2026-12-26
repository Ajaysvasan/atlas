"""Workspaces: approved roots, standalone storage, projects, metadata, Git hints, promotion, export."""

import json
import os
import zipfile
import io
from pathlib import Path

import pytest

from coding_layer.errors import Conflict, Invalid, NotFound, RootUnavailable, Stale
from coding_layer.workspaces import STATE_DIR, git_hints

from .conftest import ALICE, BOB


def test_grant_refuses_home_root_and_atlas_storage(manager, settings):
    with pytest.raises(Invalid):
        manager.grant_root(ALICE, Path.home())
    with pytest.raises(Invalid):
        manager.grant_root(ALICE, Path(os.path.abspath(os.sep)))
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(Invalid):
        manager.grant_root(ALICE, settings.data_dir)


def test_roots_are_per_user(manager, projects):
    root = manager.grant_root(ALICE, projects)
    assert [r["root_id"] for r in manager.roots(ALICE)] == [root["root_id"]]
    assert manager.roots(BOB) == []
    with pytest.raises(NotFound):
        manager.root_path(BOB, root["root_id"])


def test_root_entries_list_folders_only(manager, projects):
    root = manager.grant_root(ALICE, projects)
    listing = manager.root_entries(ALICE, root["root_id"], "")
    assert [e["name"] for e in listing["entries"]] == ["demo"]
    inner = manager.root_entries(ALICE, root["root_id"], "demo")
    assert [e["name"] for e in inner["entries"]] == ["src"]          # node_modules and dotfiles hidden
    with pytest.raises(Exception):
        manager.root_entries(ALICE, root["root_id"], "../")


def test_open_project_writes_metadata_and_git_exclude(manager, projects):
    demo = projects / "demo"
    (demo / ".git" / "info").mkdir(parents=True)
    (demo / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (demo / ".git" / "refs" / "heads").mkdir(parents=True)
    (demo / ".git" / "refs" / "heads" / "main").write_text("a" * 40 + "\n")
    root = manager.grant_root(ALICE, projects)
    row = manager.open_project(ALICE, root["root_id"], "demo")
    meta = json.loads((demo / STATE_DIR / "workspace.json").read_text())
    assert meta["workspace_id"] == row["workspace_id"] and meta["git"]["branch"] == "main"
    assert ".atlas_coding/" in (demo / ".git" / "info" / "exclude").read_text().splitlines()
    view = manager.view(ALICE, row["workspace_id"])
    assert view.git == {"has_git": True, "branch": "main", "head": "a" * 40, "detached": False}
    # Reopening the same folder returns the same workspace and does not duplicate the exclude line.
    again = manager.open_project(ALICE, root["root_id"], "demo")
    assert again["workspace_id"] == row["workspace_id"]
    assert (demo / ".git" / "info" / "exclude").read_text().count(".atlas_coding/") == 1


def test_detached_head_hint(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("b" * 40)
    assert git_hints(tmp_path)["detached"] is True


def test_moved_folder_is_reconciled_and_copy_gets_new_identity(manager, projects):
    root = manager.grant_root(ALICE, projects)
    row = manager.open_project(ALICE, root["root_id"], "demo")
    os.rename(projects / "demo", projects / "renamed")
    moved = manager.open_project(ALICE, root["root_id"], "renamed")
    assert moved["workspace_id"] == row["workspace_id"] and moved["relative_path"] == "renamed"
    import shutil

    shutil.copytree(projects / "renamed", projects / "copy")
    copy = manager.open_project(ALICE, root["root_id"], "copy")
    assert copy["workspace_id"] != row["workspace_id"]


def test_another_users_metadata_is_never_attached(manager, projects):
    alice_root = manager.grant_root(ALICE, projects)
    alice = manager.open_project(ALICE, alice_root["root_id"], "demo")
    bob_root = manager.grant_root(BOB, projects)
    bob = manager.open_project(BOB, bob_root["root_id"], "demo")
    assert bob["workspace_id"] != alice["workspace_id"]
    # Bob's state is kept privately, so Alice's in-folder metadata is untouched.
    meta = json.loads((projects / "demo" / STATE_DIR / "workspace.json").read_text())
    assert meta["workspace_id"] == alice["workspace_id"]
    with pytest.raises(NotFound):
        manager.view(BOB, alice["workspace_id"])


def test_corrupt_metadata_is_kept_aside(manager, projects):
    (projects / "demo" / STATE_DIR).mkdir()
    (projects / "demo" / STATE_DIR / "workspace.json").write_text("{not json")
    root = manager.grant_root(ALICE, projects)
    manager.open_project(ALICE, root["root_id"], "demo")
    kept = [p.name for p in (projects / "demo" / STATE_DIR).iterdir() if ".corrupt-" in p.name]
    assert kept


def test_missing_folder_reports_missing(manager, projects):
    root = manager.grant_root(ALICE, projects)
    row = manager.open_project(ALICE, root["root_id"], "demo")
    os.rename(projects / "demo", projects / "gone")
    view = manager.view(ALICE, row["workspace_id"])
    assert view.root is None and view.warnings


def test_revoked_root_is_unavailable(manager, projects):
    root = manager.grant_root(ALICE, projects)
    manager.revoke_root(ALICE, root["root_id"])
    with pytest.raises(NotFound):
        manager.open_project(ALICE, root["root_id"], "demo")


def test_create_new_project(manager, projects):
    root = manager.grant_root(ALICE, projects)
    row = manager.create_project(ALICE, root["root_id"], "", "fresh")
    assert (projects / "fresh" / STATE_DIR / "workspace.json").exists()
    assert row["kind"] == "project"
    with pytest.raises(Conflict):
        manager.create_project(ALICE, root["root_id"], "", "fresh")
    with pytest.raises(Invalid):
        manager.create_project(ALICE, root["root_id"], "", "../escape")


def test_standalone_is_virtual_until_materialized(manager, settings):
    row = manager.create_standalone(ALICE, "Scratch", client_request_id="cr-12345678")
    assert row["state"] == "virtual" and not Path(row["private_dir"]).exists()
    assert manager.create_standalone(ALICE, "Scratch", client_request_id="cr-12345678")["workspace_id"] == row["workspace_id"]
    view = manager.materialize(ALICE, row["workspace_id"])
    assert view.root.is_dir() and str(view.root).startswith(str(settings.users_dir))
    assert ALICE not in str(view.root)                 # the folder name is a digest, not the user id


def _promote_setup(manager, projects):
    row = manager.create_standalone(ALICE, "Scratch")
    view = manager.materialize(ALICE, row["workspace_id"])
    (view.root / "app.py").write_text("print('hi')\n")
    (view.root / "pkg").mkdir()
    (view.root / "pkg" / "util.py").write_text("X = 1\n")
    root = manager.grant_root(ALICE, projects)
    return row, view, root


def test_promote_copies_verifies_and_switches(manager, projects):
    row, view, root = _promote_setup(manager, projects)
    promoted = manager.promote(ALICE, row["workspace_id"], root["root_id"], "", "saved", int(row["revision"]))
    assert promoted["kind"] == "project" and promoted["workspace_id"] == row["workspace_id"]
    assert (projects / "saved" / "app.py").read_text() == "print('hi')\n"
    assert (projects / "saved" / "pkg" / "util.py").exists()
    assert not view.root.exists()
    assert not [p for p in projects.iterdir() if p.name.startswith(".atlas-promote")]


def test_promote_refuses_non_empty_target_and_stale_revision(manager, projects):
    row, _view, root = _promote_setup(manager, projects)
    with pytest.raises(Conflict):
        manager.promote(ALICE, row["workspace_id"], root["root_id"], "", "demo", int(row["revision"]))
    with pytest.raises(Stale):
        manager.promote(ALICE, row["workspace_id"], root["root_id"], "", "new", int(row["revision"]) + 7)
    assert manager.row(ALICE, row["workspace_id"])["kind"] == "standalone"


def test_interrupted_promotion_rolls_back(manager, projects):
    row, view, root = _promote_setup(manager, projects)
    staging = projects / f".atlas-promote-{row['workspace_id']}"
    staging.mkdir()
    plan = {"stage": "copying", "staging": str(staging), "target": str(projects / "saved"), "root_id": root["root_id"],
            "relative_path": "saved", "source": str(view.root)}
    manager.store.execute("UPDATE coding_workspaces SET promotion_json = ?, state = 'promoting' WHERE workspace_id = ?",
                          (json.dumps(plan), row["workspace_id"]))
    assert manager.recover() == [f"rolled back promotion of {row['workspace_id']}"]
    assert not staging.exists() and view.root.exists()
    assert manager.row(ALICE, row["workspace_id"])["kind"] == "standalone"


def test_export_excludes_state_secrets_and_dependencies(manager, projects):
    root = manager.grant_root(ALICE, projects)
    row = manager.open_project(ALICE, root["root_id"], "demo")
    exported = manager.export(ALICE, row["workspace_id"])
    names = zipfile.ZipFile(io.BytesIO(exported["data"])).namelist()
    assert "src/calc.py" in names and "README.md" in names
    assert not any(n.startswith((".atlas_coding", "node_modules")) or n == ".env" for n in names)


def test_close_and_consent(manager, projects):
    root = manager.grant_root(ALICE, projects)
    row = manager.open_project(ALICE, root["root_id"], "demo")
    manager.set_consent(ALICE, row["workspace_id"], "anthropic", True)
    assert manager.consents(row["workspace_id"]) == ["anthropic"]
    manager.set_consent(ALICE, row["workspace_id"], "anthropic", False)
    assert manager.consents(row["workspace_id"]) == []
    with pytest.raises(NotFound):
        manager.set_consent(BOB, row["workspace_id"], "anthropic", True)
    assert manager.close(ALICE, row["workspace_id"])["status"] == "closed"


def test_unavailable_root_reports_root_unavailable(manager, projects, tmp_path):
    root = manager.grant_root(ALICE, projects)
    os.rename(projects, tmp_path / "elsewhere")
    with pytest.raises(RootUnavailable):
        manager.root_path(ALICE, root["root_id"])
