"""Every path the coding layer touches: relative, checked by its text, then contained under its root at use time.

Paths arrive from the browser and from model output, so both are treated as
hostile. A path is accepted only as a relative POSIX path with ordinary
segments; it is then walked component by component under the canonical root
with lstat, refusing links, devices and anything that resolves elsewhere, and
files are opened with O_NOFOLLOW where the platform has it and checked again
against the descriptor. Anything doubtful fails closed.
"""

import os
import re
import stat
import uuid
from pathlib import Path, PurePosixPath
from typing import Iterable

from coding_layer.errors import Invalid, NotFound, PayloadTooLarge
from portability import files as portable

MAX_PATH_CHARS = 1024
MAX_SEGMENT_CHARS = 255
_DRIVE = re.compile(r"^[A-Za-z]:")
_RESERVED = re.compile(r"^(con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³]|conin\$|conout\$)(\..*)?$", re.IGNORECASE)

# Never shown to a model, searched, indexed or exported.
EXCLUDED_DIRS = frozenset({
    ".git", ".hg", ".svn", ".atlas_coding", "node_modules", ".venv", "venv", "env", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".nox", ".gradle", ".idea", ".vscode",
    "dist", "build", "target", "out", ".next", ".nuxt", ".cache", "coverage", ".terraform",
    "bower_components", ".eggs", ".ssh", ".gnupg", ".aws", ".azure", ".kube", "site-packages",
})
BINARY_SUFFIXES = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".pdf", ".zip", ".gz", ".tgz", ".bz2",
    ".xz", ".7z", ".rar", ".tar", ".jar", ".war", ".class", ".so", ".dll", ".dylib", ".exe", ".bin",
    ".o", ".a", ".lib", ".pyc", ".pyo", ".whl", ".gguf", ".safetensors", ".pt", ".pth", ".onnx",
    ".ckpt", ".npy", ".npz", ".parquet", ".db", ".sqlite", ".sqlite3", ".woff", ".woff2", ".ttf",
    ".otf", ".eot", ".mp3", ".mp4", ".wav", ".mov", ".avi", ".mkv", ".iso", ".dmg", ".lock.db",
})
_SENSITIVE_NAMES = frozenset({
    ".env", ".netrc", ".npmrc", ".pypirc", ".pgpass", "credentials", "credentials.json", ".git-credentials",
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "secrets.env", "secrets.json", "secrets.yaml",
    "secrets.yml", ".htpasswd", "service-account.json", "keystore.jks", "coding.key",
})
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".keystore", ".jks", ".asc", ".gpg", ".kdbx", ".ppk")
# Never written by a model, whatever the user asked for.
WRITE_PROTECTED_DIRS = frozenset({".git", ".hg", ".svn", ".atlas", ".atlas_coding"})


class PathRejected(Invalid):
    code = "PATH_REJECTED"

    def __init__(self, reason: str = "That path is not allowed.") -> None:
        super().__init__(reason)


def clean_relative(path: str, *, allow_empty: bool = False) -> str:
    """The path as accepted, or PathRejected; never normalises a doubtful path into an acceptable one."""
    if not isinstance(path, str):
        raise PathRejected()
    if path == "" or path == ".":
        if allow_empty:
            return ""
        raise PathRejected("A path is required.")
    if len(path) > MAX_PATH_CHARS:
        raise PathRejected("That path is too long.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        raise PathRejected("Paths cannot contain control characters.")
    if "\\" in path or ":" in path:
        raise PathRejected("Use forward slashes and no drive letters or colons in paths.")
    if path.startswith("/") or path.startswith("~") or _DRIVE.match(path):
        raise PathRejected("Paths must be relative to the workspace.")
    parts = path.split("/")
    if parts and parts[-1] == "":
        parts = parts[:-1]
    for segment in parts:
        if segment in ("", ".", ".."):
            raise PathRejected("Paths cannot contain empty, '.' or '..' segments.")
        if len(segment) > MAX_SEGMENT_CHARS:
            raise PathRejected("A path segment is too long.")
        if segment != segment.strip() or segment.endswith("."):
            raise PathRejected("Path segments cannot start or end with spaces or end with a dot.")
        if _RESERVED.match(segment):
            raise PathRejected("That name is reserved by the operating system.")
        if any(ch in segment for ch in '<>"|?*'):
            raise PathRejected("Paths cannot contain < > \" | ? or *.")
    return "/".join(parts)


def segments(relative: str) -> list:
    return [part for part in relative.split("/") if part]


def is_sensitive(relative: str) -> bool:
    name = PurePosixPath(relative).name.lower()
    if name in _SENSITIVE_NAMES or name.startswith(".env.") or name.endswith(_SENSITIVE_SUFFIXES):
        return True
    return any(part.lower() in (".ssh", ".gnupg", ".aws", ".azure", ".kube") for part in segments(relative))


def is_excluded(relative: str) -> bool:
    """Hidden from listing, search, reads, the index and export."""
    parts = segments(relative)
    if any(part in EXCLUDED_DIRS for part in parts[:-1]) or (parts and parts[-1] in EXCLUDED_DIRS):
        return True
    return is_sensitive(relative)


def is_binary_name(relative: str) -> bool:
    lower = relative.lower()
    return any(lower.endswith(suffix) for suffix in BINARY_SUFFIXES) or lower.endswith(".min.js") \
        or lower.endswith(".min.css") or lower.endswith(".map")


def write_protected(relative: str) -> bool:
    parts = segments(relative)
    return bool(parts) and (parts[0] in WRITE_PROTECTED_DIRS or any(p in (".git", ".atlas_coding") for p in parts)) \
        or is_sensitive(relative)


def canonical_root(root: Path | str) -> Path:
    resolved = Path(os.path.realpath(str(root)))
    if not resolved.is_dir():
        raise NotFound("folder")
    return resolved


def _within(root: Path, candidate: str) -> bool:
    root_text = str(root)
    return candidate == root_text or candidate.startswith(root_text.rstrip(os.sep) + os.sep)


def resolve(root: Path, relative: str, *, expect: str = "any", create_parents: bool = False) -> Path:
    """`root / relative`, walked with lstat: no links, no special files, nothing outside root.

    expect is "file", "dir", "absent" (a new file whose parents must be real
    directories) or "any" (exists or not). With create_parents, missing parent
    directories are made one at a time and checked as they appear.
    """
    relative = clean_relative(relative, allow_empty=expect == "dir")
    current = root
    parts = segments(relative)
    for index, part in enumerate(parts):
        current = current / part
        last = index == len(parts) - 1
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            if not last and create_parents:
                os.mkdir(current, 0o755)
                info = os.lstat(current)
            elif not last:
                if expect in ("absent", "any"):
                    _check_resolved(root, current)
                    return root.joinpath(*parts)
                raise NotFound("file")
            else:
                if expect in ("file", "dir"):
                    raise NotFound("file")
                break
        except NotADirectoryError:
            raise PathRejected("A parent of that path is a file.") from None
        if stat.S_ISLNK(info.st_mode):
            raise PathRejected("Links are not followed.")
        if not last and not stat.S_ISDIR(info.st_mode):
            raise PathRejected("A parent of that path is a file.")
        if last:
            if stat.S_ISDIR(info.st_mode):
                if expect in ("file", "absent"):
                    raise PathRejected("That path is a folder.")
            elif stat.S_ISREG(info.st_mode):
                if expect == "dir":
                    raise PathRejected("That path is a file.")
                if expect == "absent":
                    raise PathRejected("That file already exists.")
            else:
                raise PathRejected("Special files are not allowed.")
    _check_resolved(root, current)
    return current


def _check_resolved(root: Path, candidate: Path) -> None:
    probe = candidate
    while not probe.exists() and probe != root and probe.parent != probe:
        probe = probe.parent
    if not _within(root, os.path.realpath(str(probe))):
        raise PathRejected("That path leads outside the workspace.")


def read_bytes(root: Path, relative: str, limit: int) -> bytes:
    """A regular file's bytes, opened without following links and checked against what was resolved."""
    path = resolve(root, relative, expect="file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise PathRejected("That file cannot be opened.") from error
    with os.fdopen(descriptor, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise PathRejected("Special files are not allowed.")
        check = os.lstat(path)
        if (check.st_ino, check.st_dev) != (info.st_ino, info.st_dev):
            raise PathRejected("The file changed while it was opened.")
        if info.st_size > limit:
            raise PayloadTooLarge(f"That file is larger than {limit} bytes.")
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise PayloadTooLarge(f"That file is larger than {limit} bytes.")
    return data


def write_atomic(root: Path, relative: str, data: bytes, *, mode: int | None = None,
                 must_not_exist: bool = False) -> Path:
    """Writes beside the target and renames over it: a reader sees the old file or the new, never half."""
    target = resolve(root, relative, expect="absent" if must_not_exist else "any", create_parents=True)
    temporary = target.parent / f".atlas-tmp-{uuid.uuid4().hex}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    descriptor = os.open(temporary, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(temporary, stat.S_IMODE(mode))
        else:
            os.chmod(temporary, 0o644)
        if must_not_exist and os.path.lexists(target):
            raise PathRejected("That file already exists.")
        resolve(root, relative, expect="absent" if must_not_exist else "any")
        portable.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    portable.fsync_directory(target.parent)
    return target


def remove_file(root: Path, relative: str) -> None:
    path = resolve(root, relative, expect="file")
    os.unlink(path)
    portable.fsync_directory(path.parent)


def walk(root: Path, start: str = "", max_entries: int = 20_000, max_depth: int = 32) -> Iterable[tuple]:
    """(relative path, lstat) for regular files under start, not following links, skipping excluded names."""
    base = resolve(root, start, expect="dir") if start else root
    stack = [(base, start, 0)]
    seen = 0
    while stack:
        directory, prefix, depth = stack.pop()
        try:
            with os.scandir(directory) as entries:
                children = sorted(entries, key=lambda entry: entry.name)
        except OSError:
            continue
        for entry in children:
            relative = f"{prefix}/{entry.name}" if prefix else entry.name
            if is_excluded(relative):
                continue
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISDIR(info.st_mode):
                if depth + 1 < max_depth:
                    stack.append((Path(entry.path), relative, depth + 1))
            elif stat.S_ISREG(info.st_mode):
                seen += 1
                if seen > max_entries:
                    return
                yield relative, info
