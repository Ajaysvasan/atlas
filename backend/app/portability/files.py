"""File locks, durable renames and process priority that behave the same on every platform."""

import os
import subprocess
import sys
import time
from pathlib import Path

WINDOWS = sys.platform == "win32"

if WINDOWS:
    import msvcrt
else:
    import fcntl

# Windows refuses to replace a file another process has open; a reader holds it for milliseconds.
REPLACE_ATTEMPTS = 50
REPLACE_PAUSE = 0.02
LOCK_POLL = 0.05


def _windows_lock(descriptor: int, blocking: bool) -> bool:
    # msvcrt locks a byte range from the current position; LK_LOCK gives up after
    # ten seconds, so a blocking lock is a loop over the non-blocking one.
    os.lseek(descriptor, 0, os.SEEK_SET)
    while True:
        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            if not blocking:
                return False
            time.sleep(LOCK_POLL)


def try_lock(descriptor: int) -> bool:
    """Take an exclusive lock on an open file without waiting; False if another process holds it."""
    if WINDOWS:
        return _windows_lock(descriptor, blocking=False)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def lock(descriptor: int) -> None:
    """Take an exclusive lock on an open file, waiting as long as it takes."""
    if WINDOWS:
        _windows_lock(descriptor, blocking=True)
    else:
        fcntl.flock(descriptor, fcntl.LOCK_EX)


def unlock(descriptor: int) -> None:
    if WINDOWS:
        os.lseek(descriptor, 0, os.SEEK_SET)
        try:
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        fcntl.flock(descriptor, fcntl.LOCK_UN)


def held_elsewhere(path: str | Path) -> bool:
    """Whether some process holds the lock on `path`. Never creates the file."""
    try:
        # msvcrt cannot lock a read-only descriptor; os.open never truncates.
        descriptor = os.open(path, os.O_RDWR if WINDOWS else os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        if WINDOWS:
            if not _windows_lock(descriptor, blocking=False):
                return True
            unlock(descriptor)
            return False
        # A shared probe on POSIX, so two monitors never block each other.
        try:
            fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        return False
    finally:
        os.close(descriptor)


def fsync_directory(path: str | Path) -> None:
    """Make a rename inside `path` durable. Windows cannot open a directory, and NTFS journals renames."""
    if WINDOWS:
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def replace(source: str | Path, target: str | Path) -> None:
    """`os.replace`, retried briefly where a reader holding `target` makes Windows refuse it."""
    for attempt in range(REPLACE_ATTEMPTS):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if not WINDOWS or attempt == REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(REPLACE_PAUSE)


def lower_priority() -> None:
    """Make the calling process yield the CPU to the application."""
    if hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass


def background_creation_flags() -> int:
    """`creationflags` for a subprocess that should run below normal priority (Windows only)."""
    return subprocess.BELOW_NORMAL_PRIORITY_CLASS if WINDOWS else 0
