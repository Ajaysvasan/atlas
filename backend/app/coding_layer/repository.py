"""CL-05: an incremental, rebuildable index of a workspace and the lexical searches over it.

The index (code_base_analysis/index.db in the workspace's private state)
records each eligible file's relative path, size, mtime and SHA-256, its
language and the definitions a per-language pattern finds. Refreshing it
compares cheap metadata first and rereads only files that changed; files that
vanished are dropped. Text search uses ripgrep with a fixed argument list and
no shell when it is installed, and a bounded built-in scan otherwise.
"""

import json
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from coding_layer import paths
from coding_layer.common import sha256_bytes
from config import get_logger

logger = get_logger(__name__)

LANGUAGES = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".java": "java", ".kt": "kotlin", ".go": "go", ".rs": "rust",
    ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp", ".cs": "csharp", ".rb": "ruby",
    ".php": "php", ".swift": "swift", ".scala": "scala", ".sh": "shell", ".html": "html", ".htm": "html",
    ".css": "css", ".scss": "css", ".md": "markdown", ".json": "json", ".yml": "yaml", ".yaml": "yaml",
    ".toml": "toml", ".sql": "sql", ".xml": "xml", ".proto": "proto", ".vue": "vue", ".svelte": "svelte",
}
MANIFESTS = ("package.json", "pyproject.toml", "requirements.txt", "pom.xml", "build.gradle", "Cargo.toml",
             "go.mod", "Gemfile", "composer.json", "setup.py", "Makefile", "CMakeLists.txt", "tsconfig.json")
_DEFINITIONS = {
    "python": re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)"),
    "javascript": re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\*?|class|const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)"),
    "typescript": re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?(?:async\s+)?(?:function\*?|class|interface|type|enum|const|let)\s+([A-Za-z_$][A-Za-z0-9_$]*)"),
    "java": re.compile(r"^\s*(?:(?:public|private|protected|static|final|abstract|sealed)\s+)*(?:class|interface|enum|record)\s+([A-Za-z_][A-Za-z0-9_]*)|^\s*(?:(?:public|private|protected|static|final|synchronized|abstract)\s+)+[\w<>\[\],\s]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    "kotlin": re.compile(r"^\s*(?:\w+\s+)*(?:fun|class|object|interface)\s+([A-Za-z_][A-Za-z0-9_]*)"),
    "go": re.compile(r"^\s*(?:func(?:\s*\([^)]*\))?|type)\s+([A-Za-z_][A-Za-z0-9_]*)"),
    "rust": re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|type|mod)\s+([A-Za-z_][A-Za-z0-9_]*)"),
    "csharp": re.compile(r"^\s*(?:(?:public|private|protected|internal|static|sealed|abstract|partial)\s+)*(?:class|interface|struct|enum|record)\s+([A-Za-z_][A-Za-z0-9_]*)"),
    "ruby": re.compile(r"^\s*(?:def|class|module)\s+([A-Za-z_][A-Za-z0-9_?!.]*)"),
    "php": re.compile(r"^\s*(?:(?:public|private|protected|static|abstract|final)\s+)*(?:function|class|interface|trait)\s+([A-Za-z_][A-Za-z0-9_]*)"),
    "c": re.compile(r"^[A-Za-z_][\w\s\*]*\s\**([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*$"),
    "cpp": re.compile(r"^\s*(?:class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)|^[A-Za-z_][\w\s\*:&<>]*\s\**([A-Za-z_][A-Za-z0-9_:]*)\s*\([^;]*$"),
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, sha256 TEXT,
                                  language TEXT, lines INTEGER, indexed_at REAL);
CREATE TABLE IF NOT EXISTS symbols (path TEXT, name TEXT, line INTEGER, kind TEXT);
CREATE INDEX IF NOT EXISTS symbols_name ON symbols (name);
CREATE INDEX IF NOT EXISTS symbols_path ON symbols (path);
"""


@dataclass(frozen=True)
class SearchResult:
    hits: List[Tuple[str, int, str]]
    truncated: bool
    engine: str


def language_of(relative: str) -> str:
    return LANGUAGES.get(os.path.splitext(relative)[1].lower(), "")


def looks_binary(data: bytes) -> bool:
    return b"\x00" in data[:8192]


def ripgrep() -> str | None:
    return shutil.which("rg")


class RepositoryIndex:
    """One per workspace root; the database is a cache and is rebuilt if unreadable."""

    _locks: Dict[str, threading.Lock] = {}
    _guard = threading.Lock()

    def __init__(self, root: Path, state_dir: Path, max_files: int, max_file_bytes: int) -> None:
        self.root = root
        self.database = state_dir / "code_base_analysis" / "index.db"
        self.map_file = state_dir / "code_base_analysis" / "repository_map.md"
        self.max_files = max_files
        self.max_file_bytes = max_file_bytes
        with RepositoryIndex._guard:
            self.__lock = RepositoryIndex._locks.setdefault(str(self.database), threading.Lock())

    def _connect(self) -> sqlite3.Connection:
        self.database.parent.mkdir(parents=True, exist_ok=True)
        connection = None
        try:
            connection = sqlite3.connect(str(self.database), timeout=10.0)
            connection.executescript(SCHEMA)
        except sqlite3.DatabaseError:
            if connection is not None:
                connection.close()          # Windows cannot delete a file that is still open
            for suffix in ("", "-wal", "-shm"):
                try:
                    os.unlink(f"{self.database}{suffix}")
                except OSError:
                    pass
            connection = sqlite3.connect(str(self.database), timeout=10.0)
            connection.executescript(SCHEMA)
        return connection

    def refresh(self) -> Dict[str, int]:
        """Brings the index up to date; returns counts of added, changed, removed and unchanged files."""
        counts = {"added": 0, "changed": 0, "removed": 0, "unchanged": 0}
        with self.__lock:
            connection = self._connect()
            try:
                known = {row[0]: (row[1], row[2]) for row in connection.execute("SELECT path, size, mtime_ns FROM files")}
                seen = set()
                for relative, info in paths.walk(self.root, max_entries=self.max_files):
                    if relative.startswith(".atlas_coding/") or paths.is_binary_name(relative):
                        continue
                    if info.st_size > self.max_file_bytes:
                        continue
                    seen.add(relative)
                    if known.get(relative) == (info.st_size, info.st_mtime_ns):
                        counts["unchanged"] += 1
                        continue
                    try:
                        data = paths.read_bytes(self.root, relative, self.max_file_bytes)
                    except Exception:
                        continue
                    if looks_binary(data):
                        seen.discard(relative)
                        continue
                    counts["changed" if relative in known else "added"] += 1
                    self._store(connection, relative, info, data)
                for gone in set(known) - seen:
                    connection.execute("DELETE FROM files WHERE path = ?", (gone,))
                    connection.execute("DELETE FROM symbols WHERE path = ?", (gone,))
                    counts["removed"] += 1
                connection.commit()
                self._write_map(connection)
            finally:
                connection.close()
        return counts

    def update_paths(self, relatives: List[str]) -> None:
        """Reindexes just these paths after a verified apply or undo."""
        with self.__lock:
            connection = self._connect()
            try:
                for relative in relatives:
                    connection.execute("DELETE FROM files WHERE path = ?", (relative,))
                    connection.execute("DELETE FROM symbols WHERE path = ?", (relative,))
                    try:
                        full = paths.resolve(self.root, relative, expect="file")
                        info = os.lstat(full)
                        data = paths.read_bytes(self.root, relative, self.max_file_bytes)
                    except Exception:
                        continue
                    if not looks_binary(data):
                        self._store(connection, relative, info, data)
                connection.commit()
            finally:
                connection.close()

    def _store(self, connection, relative: str, info, data: bytes) -> None:
        text = data.decode("utf-8", errors="replace")
        language = language_of(relative)
        connection.execute("DELETE FROM symbols WHERE path = ?", (relative,))
        connection.execute(
            "INSERT OR REPLACE INTO files (path, size, mtime_ns, sha256, language, lines, indexed_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (relative, info.st_size, info.st_mtime_ns, sha256_bytes(data), language, text.count("\n") + 1, time.time()))
        pattern = _DEFINITIONS.get(language)
        if pattern is None:
            return
        rows = []
        for number, line in enumerate(text.splitlines()[:20000], start=1):
            match = pattern.match(line)
            if match:
                name = next((g for g in match.groups() if g), None)
                if name and name not in ("if", "for", "while", "switch", "return", "else"):
                    rows.append((relative, name, number, "definition"))
        connection.executemany("INSERT INTO symbols (path, name, line, kind) VALUES (?,?,?,?)", rows[:2000])

    def _write_map(self, connection) -> None:
        files = connection.execute("SELECT path, language, lines FROM files ORDER BY path").fetchall()
        languages: Dict[str, int] = {}
        for _path, language, _lines in files:
            if language:
                languages[language] = languages.get(language, 0) + 1
        lines = ["# Repository map", "", f"{len(files)} indexed files.", ""]
        if languages:
            lines.append("Languages: " + ", ".join(f"{k} ({v})" for k, v in sorted(languages.items(), key=lambda kv: -kv[1])))
            lines.append("")
        manifests = [p for p, _l, _n in files if os.path.basename(p) in MANIFESTS]
        if manifests:
            lines.append("Manifests: " + ", ".join(manifests[:30]))
        tests = [p for p, _l, _n in files if "test" in p.lower()]
        if tests:
            lines.append(f"Test files: {len(tests)} (e.g. " + ", ".join(tests[:8]) + ")")
        lines.append("")
        lines.append("## Files")
        for path, language, count in files[:400]:
            lines.append(f"- {path} ({language or 'text'}, {count} lines)")
        if len(files) > 400:
            lines.append(f"- … {len(files) - 400} more")
        text = "\n".join(lines) + "\n"
        self.map_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.map_file.with_suffix(".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, self.map_file)

    def summary(self, max_chars: int = 4000) -> str:
        try:
            text = self.map_file.read_text(encoding="utf-8")
        except OSError:
            return ""
        return text if len(text) <= max_chars else text[:max_chars] + "\n… (map truncated)\n"

    def files(self, pattern: str = "", limit: int = 200) -> Tuple[List[str], bool]:
        with self.__lock:
            connection = self._connect()
            try:
                if pattern:
                    like = "%" + pattern.replace("\\", "").replace("%", "").replace("_", "\\_") + "%"
                    rows = connection.execute("SELECT path FROM files WHERE path LIKE ? ESCAPE '\\' ORDER BY path "
                                              "LIMIT ?", (like, limit + 1)).fetchall()
                else:
                    rows = connection.execute("SELECT path FROM files ORDER BY path LIMIT ?", (limit + 1,)).fetchall()
            finally:
                connection.close()
        names = [r[0] for r in rows]
        return names[:limit], len(names) > limit

    def definitions(self, name: str, limit: int = 30) -> List[Tuple[str, int]]:
        with self.__lock:
            connection = self._connect()
            try:
                rows = connection.execute("SELECT path, line FROM symbols WHERE name = ? ORDER BY path, line LIMIT ?",
                                          (name, limit)).fetchall()
            finally:
                connection.close()
        return [(r[0], r[1]) for r in rows]

    def fingerprint(self, relative: str) -> str | None:
        with self.__lock:
            connection = self._connect()
            try:
                row = connection.execute("SELECT sha256 FROM files WHERE path = ?", (relative,)).fetchone()
            finally:
                connection.close()
        return row[0] if row else None

    # ------------------------------------------------------------------ search

    def search(self, query: str, *, limit: int, timeout: float, whole_word: bool = False,
               within: str = "") -> SearchResult:
        if not query or len(query) > 200 or any(ord(ch) < 32 for ch in query):
            return SearchResult([], False, "none")
        tool = ripgrep()
        if tool:
            try:
                return self._ripgrep(tool, query, limit, timeout, whole_word, within)
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                logger.warning("ripgrep failed (%s); using the built-in search", error.__class__.__name__)
        return self._scan(query, limit, timeout, whole_word, within)

    def _ripgrep(self, tool: str, query: str, limit: int, timeout: float, whole_word: bool,
                 within: str) -> SearchResult:
        arguments = [tool, "--json", "--fixed-strings", "--no-config", "--no-follow", "--max-columns", "300",
                     "--max-filesize", str(self.max_file_bytes), "--max-count", "20", "--hidden"]
        if whole_word:
            arguments.append("--word-regexp")
        for name in sorted(paths.EXCLUDED_DIRS):
            arguments += ["--glob", f"!**/{name}/**"]
        arguments += ["--", query, within or "."]
        process = subprocess.run(arguments, cwd=str(self.root), capture_output=True, timeout=timeout,
                                 env={"PATH": os.environ.get("PATH", ""), "RIPGREP_CONFIG_PATH": ""},
                                 stdin=subprocess.DEVNULL, check=False)
        if process.returncode not in (0, 1):
            raise ValueError("ripgrep exit code")
        hits, truncated = [], False
        for line in process.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") != "match":
                continue
            data = event["data"]
            relative = (data.get("path") or {}).get("text", "")
            if relative.startswith("./"):
                relative = relative[2:]
            if not relative or paths.is_excluded(relative) or paths.is_binary_name(relative):
                continue
            text = ((data.get("lines") or {}).get("text") or "").rstrip("\n")[:300]
            hits.append((relative, int(data.get("line_number") or 0), text))
            if len(hits) > limit:
                truncated = True
                break
        return SearchResult(hits[:limit], truncated, "ripgrep")

    def _scan(self, query: str, limit: int, timeout: float, whole_word: bool, within: str) -> SearchResult:
        deadline = time.monotonic() + timeout
        word = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(query) + r"(?![A-Za-z0-9_])") if whole_word else None
        hits, truncated = [], False
        for relative, info in paths.walk(self.root, within, max_entries=self.max_files):
            if time.monotonic() > deadline:
                truncated = True
                break
            if paths.is_binary_name(relative) or info.st_size > self.max_file_bytes or relative.startswith(".atlas_coding/"):
                continue
            try:
                data = paths.read_bytes(self.root, relative, self.max_file_bytes)
            except Exception:
                continue
            if looks_binary(data):
                continue
            for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), start=1):
                if (word.search(line) if word else query in line):
                    hits.append((relative, number, line[:300]))
                    if len(hits) > limit:
                        return SearchResult(hits[:limit], True, "builtin")
        return SearchResult(hits[:limit], truncated, "builtin")
