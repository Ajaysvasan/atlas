"""Safe paths, the coding database and the credential vault."""

import os
import sqlite3
import stat
import time
from pathlib import Path

import pytest

from coding_layer import paths
from coding_layer.errors import NotFound, PayloadTooLarge
from coding_layer.store import MIGRATIONS, CodingStore
from coding_layer.vault import Secret, Vault, WrappingKeyUnavailable

POSIX = os.name == "posix"


@pytest.mark.parametrize("bad", [
    "", "/etc/passwd", "../x", "a/../b", "./a", "a//b", "a\\b", "C:/x", "c:x", "~/x", "a/./b", "x\x00y", "x\ny",
    "con", "src/NUL.txt", "a/b ", " a", "a.", "a|b", "a*b", "x" * 1100, "a/" + "b" * 300,
])
def test_clean_relative_rejects(bad):
    with pytest.raises(paths.PathRejected):
        paths.clean_relative(bad)


@pytest.mark.parametrize("good", ["a", "src/main.py", ".github/workflows/ci.yml", "dir with space/file.txt"])
def test_clean_relative_accepts(good):
    assert paths.clean_relative(good) == good


def test_sensitive_and_excluded_names():
    for name in (".env", "config/.env.local", "id_rsa", "keys/server.pem", "secrets.json", ".git/config",
                 "node_modules/x/y.js", ".atlas_coding/workspace.json"):
        assert paths.is_excluded(name), name
    assert not paths.is_excluded("src/env.py")
    assert paths.write_protected(".git/HEAD") and paths.write_protected(".atlas/instructions.md")
    assert not paths.write_protected("src/a.py")


@pytest.mark.skipif(not POSIX, reason="symlinks need privileges on Windows")
def test_resolve_refuses_symlinks_and_escapes(tmp_path):
    root = tmp_path / "root"
    (root / "inside").mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (root / "link.txt").symlink_to(outside)
    (root / "dirlink").symlink_to(tmp_path)
    with pytest.raises(paths.PathRejected):
        paths.resolve(root, "link.txt")
    with pytest.raises(paths.PathRejected):
        paths.resolve(root, "dirlink/outside.txt")
    with pytest.raises(paths.PathRejected):
        paths.read_bytes(root, "link.txt", 100)


@pytest.mark.skipif(not POSIX, reason="FIFOs are POSIX only")
def test_special_files_are_refused(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(paths.PathRejected):
        paths.read_bytes(tmp_path, "pipe", 100)


def test_read_bytes_limits_and_missing(tmp_path):
    (tmp_path / "big.txt").write_bytes(b"x" * 2000)
    with pytest.raises(PayloadTooLarge):
        paths.read_bytes(tmp_path, "big.txt", 1000)
    with pytest.raises(NotFound):
        paths.read_bytes(tmp_path, "nope.txt", 1000)


def test_write_atomic_creates_parents_and_respects_must_not_exist(tmp_path):
    paths.write_atomic(tmp_path, "a/b/c.txt", b"hello")
    assert (tmp_path / "a/b/c.txt").read_bytes() == b"hello"
    with pytest.raises(Exception):
        paths.write_atomic(tmp_path, "a/b/c.txt", b"again", must_not_exist=True)
    assert not [p for p in (tmp_path / "a/b").iterdir() if p.name.endswith(".tmp")]


def test_walk_skips_excluded_and_links(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.py").write_text("x")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules/b.js").write_text("x")
    found = [relative for relative, _ in paths.walk(tmp_path, max_entries=100)]
    assert "src/a.py" in found and not any(p.startswith("node_modules") for p in found)


# ---------------------------------------------------------------- store


def test_migrations_are_idempotent_and_private(settings):
    store = CodingStore(settings.database)
    assert store.migrate() == len(MIGRATIONS)
    assert store.migrate() == len(MIGRATIONS)
    store.close()
    if POSIX:
        assert stat.S_IMODE(os.stat(settings.database).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(settings.data_dir).st_mode) == 0o700


def test_newer_schema_is_refused(settings):
    store = CodingStore(settings.database)
    store.migrate()
    store.close()
    raw = sqlite3.connect(settings.database)
    raw.execute(f"PRAGMA user_version = {len(MIGRATIONS) + 5}")
    raw.close()
    with pytest.raises(RuntimeError):
        CodingStore(settings.database)


def test_ownership_foreign_keys(store):
    with pytest.raises(sqlite3.IntegrityError):
        store.execute("INSERT INTO coding_sessions (session_id, workspace_id, user_id, title, created_at, updated_at) "
                      "VALUES ('s','missing','u','t','x','x')")


def test_failed_transaction_rolls_back(store):
    with pytest.raises(ValueError):
        with store.transaction():
            store.execute("INSERT INTO coding_profiles (user_id, updated_at) VALUES ('u1', 'x')")
            raise ValueError("boom")
    assert store.one("SELECT * FROM coding_profiles WHERE user_id = 'u1'") is None


# ---------------------------------------------------------------- vault


def test_seal_open_roundtrip_bound_to_associated_data(tmp_path):
    vault = Vault(tmp_path / "k" / "coding.key", 60)
    assert vault.secure
    blob = vault.seal(Secret("sk-abc-123"), "user:anthropic")
    assert b"sk-abc-123" not in blob
    assert vault.open(blob, "user:anthropic").reveal() == "sk-abc-123"
    with pytest.raises(WrappingKeyUnavailable):
        vault.open(blob, "other-user:anthropic")
    if POSIX:
        assert stat.S_IMODE(os.stat(tmp_path / "k" / "coding.key").st_mode) == 0o600


def test_a_different_wrapping_key_cannot_open(tmp_path):
    blob = Vault(tmp_path / "a.key", 60).seal(Secret("sk-1"), "x")
    with pytest.raises(WrappingKeyUnavailable):
        Vault(tmp_path / "b.key", 60).open(blob, "x")


@pytest.mark.skipif(not POSIX, reason="POSIX permission bits")
def test_world_readable_key_file_is_refused(tmp_path):
    key = tmp_path / "coding.key"
    key.write_bytes(os.urandom(32))
    key.chmod(0o644)
    vault = Vault(key, 60)
    assert not vault.secure
    with pytest.raises(WrappingKeyUnavailable):
        vault.seal(Secret("sk"), "x")


def test_secret_never_prints():
    secret = Secret("sk-live-should-not-print")
    assert "sk-live" not in repr(secret) and "sk-live" not in str(secret) and "sk-live" not in f"{secret}"


def test_session_keys_expire(tmp_path):
    vault = Vault(tmp_path / "coding.key", 1)
    vault.put_session("u", "openai", Secret("sk-x"), "ref")
    assert vault.session("u", "openai").reference == "ref"
    time.sleep(1.1)
    assert vault.session("u", "openai") is None


def test_environment_cannot_point_tests_at_real_coding_data(monkeypatch, tmp_path):
    from config import Config
    from coding_layer.settings import CodingSettings

    defaults = CodingSettings.from_environment()
    assert defaults.data_dir == Path(Config.CODING_DIR) and defaults.models_dir == Path(Config.CODING_MODELS_DIR)
    monkeypatch.setenv("ATLAS_CODING_DIR", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("ATLAS_CODING_MODELS_DIR", str(tmp_path / "models"))
    moved = CodingSettings.from_environment()
    assert moved.data_dir == tmp_path / "elsewhere" and moved.models_dir == tmp_path / "models"
