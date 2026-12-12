"""portability.files: locks, durable renames and priority, the same calls on every platform."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from portability import files

APP = Path(__file__).resolve().parents[2]

HOLD = """
import os, sys
sys.path.insert(0, sys.argv[2])
from portability import files
descriptor = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600)
assert files.try_lock(descriptor)
print("held", flush=True)
sys.stdin.readline()
"""


@pytest.fixture
def holder(tmp_path):
    lock = tmp_path / "x.lock"
    process = subprocess.Popen([sys.executable, "-c", HOLD, str(lock), str(APP)],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert process.stdout.readline().strip() == "held"
    yield lock
    process.stdin.close()
    process.wait(timeout=30)


class TestLocks:
    def test_a_lock_held_by_another_process_is_seen_and_refused(self, holder):
        assert files.held_elsewhere(holder)
        descriptor = os.open(holder, os.O_RDWR)
        try:
            assert not files.try_lock(descriptor)
        finally:
            os.close(descriptor)

    def test_a_free_lock_is_taken_and_released(self, tmp_path):
        descriptor = os.open(tmp_path / "x.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            assert files.try_lock(descriptor)
            files.unlock(descriptor)
            files.lock(descriptor)
            files.unlock(descriptor)
        finally:
            os.close(descriptor)
        assert not files.held_elsewhere(tmp_path / "x.lock")

    def test_probing_never_creates_the_file(self, tmp_path):
        assert not files.held_elsewhere(tmp_path / "missing.lock")
        assert not (tmp_path / "missing.lock").exists()


class TestDurableFiles:
    def test_replace_and_directory_fsync(self, tmp_path):
        (tmp_path / "new").write_text("b")
        (tmp_path / "old").write_text("a")
        files.replace(tmp_path / "new", tmp_path / "old")
        files.fsync_directory(tmp_path)
        assert (tmp_path / "old").read_text() == "b" and not (tmp_path / "new").exists()

    def test_replace_retries_a_sharing_violation_on_windows(self, tmp_path, monkeypatch):
        calls = []

        def flaky(source, target):
            calls.append(1)
            if len(calls) < 3:
                raise PermissionError("in use")

        monkeypatch.setattr(files, "WINDOWS", True)
        monkeypatch.setattr(files, "REPLACE_PAUSE", 0)
        monkeypatch.setattr(files.os, "replace", flaky)
        files.replace("a", "b")
        assert len(calls) == 3

    def test_replace_does_not_retry_elsewhere(self, monkeypatch):
        monkeypatch.setattr(files, "WINDOWS", False)
        monkeypatch.setattr(files.os, "replace", lambda s, t: (_ for _ in ()).throw(PermissionError()))
        with pytest.raises(PermissionError):
            files.replace("a", "b")

    def test_directory_fsync_is_skipped_on_windows(self, monkeypatch):
        monkeypatch.setattr(files, "WINDOWS", True)
        monkeypatch.setattr(files.os, "open", lambda *a: pytest.fail("Windows cannot open a directory"))
        files.fsync_directory("anything")


class TestPriority:
    def test_lower_priority_without_os_nice(self, monkeypatch):
        monkeypatch.delattr(files.os, "nice", raising=False)
        files.lower_priority()

    def test_creation_flags_only_on_windows(self, monkeypatch):
        monkeypatch.setattr(files, "WINDOWS", False)
        assert files.background_creation_flags() == 0
