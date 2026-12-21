"""The repository index, lexical search (ripgrep and built-in) and the read-only model tools."""

import shutil

import pytest

from coding_layer import repository
from coding_layer.instructions import load as load_instructions
from coding_layer.repository import RepositoryIndex
from coding_layer.tools import Overlay, ToolExecutor

from .conftest import ALICE


@pytest.fixture
def demo(manager, projects):
    root = manager.grant_root(ALICE, projects)
    row = manager.open_project(ALICE, root["root_id"], "demo")
    return manager.view(ALICE, row["workspace_id"])


@pytest.fixture
def index(demo, settings):
    built = RepositoryIndex(demo.root, demo.state_dir, settings.max_index_files, settings.max_file_bytes)
    built.refresh()
    return built


def test_index_is_incremental_and_skips_excluded(demo, settings):
    index = RepositoryIndex(demo.root, demo.state_dir, settings.max_index_files, settings.max_file_bytes)
    first = index.refresh()
    assert first["added"] == 2                       # calc.py and README.md; not .env, node_modules or state
    assert index.refresh() == {"added": 0, "changed": 0, "removed": 0, "unchanged": 2}
    (demo.root / "src" / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    (demo.root / "README.md").unlink()
    (demo.root / "new.py").write_text("class Thing:\n    pass\n")
    (demo.root / "blob.dat").write_bytes(b"\x00\x01binary")
    assert index.refresh() == {"added": 1, "changed": 1, "removed": 1, "unchanged": 0}
    assert index.definitions("Thing") == [("new.py", 1)]
    assert "repository" in index.summary().lower()


def test_corrupt_index_is_rebuilt(demo, settings, index):
    index.database.write_bytes(b"this is not sqlite" * 100)
    rebuilt = RepositoryIndex(demo.root, demo.state_dir, settings.max_index_files, settings.max_file_bytes)
    assert rebuilt.refresh()["added"] == 2


@pytest.mark.parametrize("engine", ["builtin", "ripgrep"])
def test_search_engines_agree(index, monkeypatch, engine):
    if engine == "ripgrep" and shutil.which("rg") is None:
        pytest.skip("ripgrep is not installed here")
    if engine == "builtin":
        monkeypatch.setattr(repository, "ripgrep", lambda: None)
    result = index.search("return a", limit=10, timeout=5)
    assert result.engine == engine
    assert ("src/calc.py", 2, "    return a - b") in result.hits
    assert not any(p.startswith("node_modules") or p == ".env" for p, _, _ in result.hits)
    # Literal, not a regex; and a whole-word search does not match inside identifiers.
    assert index.search("a.*b", limit=10, timeout=5).hits == []
    assert index.search("mu", limit=10, timeout=5, whole_word=True).hits == []


def test_search_refuses_control_characters(index):
    assert index.search("x\n--pre=sh", limit=10, timeout=5).hits == []


def test_read_tools_record_evidence(demo, index, settings):
    tools = ToolExecutor(demo.root, index, settings)
    result = tools.run("read_file", {"path": "src/calc.py"})
    assert "evidence read_1" in result.text and "2\t    return a - b" in result.text
    assert tools.evidence["read_1"].path == "src/calc.py"
    assert tools.read_hashes["src/calc.py"] == tools.evidence["read_1"].sha256
    ranged = tools.run("read_range", {"path": "src/calc.py", "start": 5, "end": 6})
    assert "lines 5-6" in ranged.text and "def mul" in ranged.text


@pytest.mark.parametrize("arguments", [{"path": ".env"}, {"path": "../outside"}, {"path": "node_modules/pkg/index.js"},
                                       {"path": ".atlas_coding/workspace.json"}, {"path": "/etc/passwd"}])
def test_read_tools_refuse_unsafe_paths(demo, index, settings, arguments):
    result = ToolExecutor(demo.root, index, settings).run("read_file", arguments)
    assert result.error and "SECRET" not in result.text


def test_unknown_tool_and_arguments_are_errors(demo, index, settings):
    tools = ToolExecutor(demo.root, index, settings)
    assert tools.run("run_shell", {"command": "ls"}).error
    assert tools.run("read_file", {"path": "src/calc.py", "mode": "w"}).error
    assert tools.run("read_file", {}).error


def test_listing_hides_excluded_entries(demo, index, settings):
    text = ToolExecutor(demo.root, index, settings).run("list_directory", {"path": "", "depth": 2}).text
    assert "src/" in text and "calc.py" in text
    assert ".env" not in text and "node_modules" not in text and ".atlas_coding" not in text


def test_tool_output_is_truncated(demo, index, settings):
    (demo.root / "long.txt").write_text("\n".join(f"line {i} " + "x" * 80 for i in range(3000)))
    result = ToolExecutor(demo.root, index, settings).run("read_file", {"path": "long.txt"})
    assert result.truncated and len(result.text) < settings.max_tool_result_chars + 200


def test_overlay_shows_pending_version(demo, index, settings):
    overlay = Overlay({"src/calc.py": "def add(a, b):\n    return a + b\n", "src/new.py": "X = 2\n"}, "diff text")
    tools = ToolExecutor(demo.root, index, settings, overlay)
    read = tools.run("read_file", {"path": "src/calc.py"})
    assert "PENDING PROPOSAL VERSION" in read.text and "a + b" in read.text
    assert "new in the pending proposal" in tools.run("list_directory", {"path": "src"}).text
    assert "diff text" in tools.run("get_diff", {}).text


def test_definitions_and_references(demo, index, settings):
    tools = ToolExecutor(demo.root, index, settings)
    assert "src/calc.py:1" in tools.run("find_definition", {"symbol": "add"}).text
    assert "src/calc.py" in tools.run("find_references", {"symbol": "mul"}).text


def test_instructions_are_loaded_with_provenance(demo):
    (demo.root / ".atlas").mkdir()
    (demo.root / ".atlas" / "instructions.md").write_text("Use tabs.\n")
    (demo.root / ".atlas" / "skills").mkdir()
    (demo.root / ".atlas" / "skills" / "database-migrations.md").write_text("Always add a down migration.\n")
    (demo.root / ".atlas" / "skills" / "frontend.md").write_text("Use React.\n")
    found = load_instructions(demo.root, "write the database migration for users")
    paths = [item.path for item in found]
    assert ".atlas/instructions.md" in paths and ".atlas/skills/database-migrations.md" in paths
    assert ".atlas/skills/frontend.md" not in paths
    assert all(len(item.sha256) == 64 for item in found)
