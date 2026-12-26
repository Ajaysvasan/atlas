"""CL-10: the read-only tools a model may ask for, executed deterministically with hard limits.

No tool runs a command the model wrote, reaches the network, or sees a path
outside the workspace. Every read records evidence (relative path, line range
and the backend's SHA-256 of the whole file at that moment) under an id the
model can cite, so an edit is bound to what was actually read. Reads of a file
with a pending proposal in this conversation show the proposed version,
labelled as such.
"""

import os
import stat
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

from coding_layer import paths
from coding_layer.common import sha256_bytes
from coding_layer.errors import CodingError
from coding_layer.repository import RepositoryIndex, looks_binary
from coding_layer.settings import CodingSettings

MAX_RANGE_LINES = 400

TOOL_SPECS: List[Dict] = [
    {"name": "list_directory", "description": "List files and folders under a workspace-relative folder.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string", "description": "Folder relative to the workspace root; empty for the root."},
         "depth": {"type": "integer", "description": "1 to 3 levels."}}, "required": []}},
    {"name": "find_files", "description": "Find files whose relative path contains the given text.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}},
    {"name": "search_text", "description": "Search file contents for a literal string (not a regex).",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string"}, "path": {"type": "string", "description": "Optional folder to search in."},
         "whole_word": {"type": "boolean"}}, "required": ["query"]}},
    {"name": "read_file", "description": "Read a whole text file (large files are cut; then use read_range).",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "read_range", "description": "Read lines start..end (1-based, inclusive) of a text file.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}},
         "required": ["path", "start", "end"]}},
    {"name": "find_definition", "description": "Find where a function, class or type is defined (pattern-based).",
     "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}},
    {"name": "find_references", "description": "Find whole-word uses of a symbol.",
     "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}},
    {"name": "get_diff", "description": "Show the diff of this conversation's pending proposal, if any.",
     "parameters": {"type": "object", "properties": {}, "required": []}},
]
TOOL_NAMES = frozenset(spec["name"] for spec in TOOL_SPECS)


@dataclass
class Evidence:
    evidence_id: str
    path: str
    start: int
    end: int
    sha256: str                        # of the whole file as read (disk, or the pending version)
    pending: bool = False


@dataclass
class ToolResult:
    text: str
    paths: List[str] = field(default_factory=list)
    truncated: bool = False
    error: bool = False
    new_evidence: int = 0


class Overlay:
    """The pending proposal's version of files, for the conversation that owns it."""

    def __init__(self, files: Dict[str, str | None] | None = None, diff: str = "") -> None:
        self.files = dict(files or {})     # path -> proposed text, or None when deleted
        self.diff = diff

    def get(self, relative: str) -> Tuple[bool, str | None]:
        if relative in self.files:
            return True, self.files[relative]
        return False, None


class ToolExecutor:
    def __init__(self, root, index: RepositoryIndex | None, settings: CodingSettings,
                 overlay: Overlay | None = None, cancelled: Callable[[], bool] = lambda: False) -> None:
        self.root = root
        self.index = index
        self.settings = settings
        self.overlay = overlay or Overlay()
        self.cancelled = cancelled
        self.evidence: Dict[str, Evidence] = {}
        self.read_hashes: Dict[str, str] = {}   # path -> sha256 seen by the most recent read
        self.__counter = 0

    def run(self, name: str, arguments: Dict) -> ToolResult:
        if name not in TOOL_NAMES:
            return ToolResult(f"Unknown tool {name!r}. Available: {', '.join(sorted(TOOL_NAMES))}.", error=True)
        if not isinstance(arguments, dict):
            return ToolResult("Tool arguments must be an object.", error=True)
        if self.root is None and name != "get_diff":
            return ToolResult("This workspace has no files yet. Propose new files to create them.", error=True)
        started = time.monotonic()
        try:
            result = getattr(self, f"_{name}")(**_known(arguments, name))
        except CodingError as error:
            result = ToolResult(f"{name} failed: {error.message}", error=True)
        except TypeError:
            result = ToolResult(f"{name} got unexpected or missing arguments.", error=True)
        except OSError:
            result = ToolResult(f"{name} could not read that path.", error=True)
        if len(result.text) > self.settings.max_tool_result_chars:
            result.text = result.text[: self.settings.max_tool_result_chars] + \
                "\n[output truncated at the tool limit; narrow the request]"
            result.truncated = True
        result.text += f"\n[{name} took {int((time.monotonic() - started) * 1000)} ms]"
        return result

    # ------------------------------------------------------------------ helpers

    def _record(self, relative: str, start: int, end: int, digest: str, pending: bool) -> str:
        self.__counter += 1
        evidence_id = f"read_{self.__counter}"
        self.evidence[evidence_id] = Evidence(evidence_id, relative, start, end, digest, pending)
        self.read_hashes[relative] = digest
        return evidence_id

    def _text_of(self, relative: str) -> Tuple[str, str, bool]:
        """(text, sha256, pending) for a readable text file, from the overlay first."""
        relative = paths.clean_relative(relative)
        if paths.is_excluded(relative) or relative.startswith(".atlas_coding/"):
            raise CodingError("That file is excluded from coding (private, generated or sensitive).")
        present, staged = self.overlay.get(relative)
        if present:
            if staged is None:
                raise CodingError("That file is deleted in the pending proposal.")
            return staged, sha256_bytes(staged.encode("utf-8")), True
        if paths.is_binary_name(relative):
            raise CodingError("That is a binary file.")
        data = paths.read_bytes(self.root, relative, self.settings.max_file_bytes)
        if looks_binary(data):
            raise CodingError("That is a binary file.")
        return data.decode("utf-8", errors="replace"), sha256_bytes(data), False

    @staticmethod
    def _numbered(lines: List[str], first: int) -> str:
        width = len(str(first + len(lines)))
        return "\n".join(f"{str(first + i).rjust(width)}\t{line}" for i, line in enumerate(lines))

    # ------------------------------------------------------------------ tools

    def _list_directory(self, path: str = "", depth: int = 1) -> ToolResult:
        relative = paths.clean_relative(path or "", allow_empty=True)
        depth = max(1, min(3, int(depth or 1)))
        base = paths.resolve(self.root, relative, expect="dir") if relative else self.root
        lines: List[str] = []
        truncated = False

        def visit(directory, prefix, level):
            nonlocal truncated
            try:
                with os.scandir(directory) as scan:
                    children = sorted(scan, key=lambda entry: (not entry.is_dir(follow_symlinks=False), entry.name))
            except OSError:
                return
            for entry in children:
                child = f"{prefix}/{entry.name}" if prefix else entry.name
                if paths.is_excluded(child) or child.startswith(".atlas_coding"):
                    continue
                if len(lines) >= self.settings.max_list_entries:
                    truncated = True
                    return
                info = entry.stat(follow_symlinks=False)
                indent = "  " * (level - 1)
                if stat.S_ISDIR(info.st_mode):
                    lines.append(f"{indent}{entry.name}/")
                    if level < depth:
                        visit(entry.path, child, level + 1)
                elif stat.S_ISREG(info.st_mode):
                    lines.append(f"{indent}{entry.name} ({info.st_size} bytes)")
        visit(base, relative, 1)
        for staged, content in sorted(self.overlay.files.items()):
            if content is not None and staged.startswith(relative) and not os.path.lexists(self.root / staged):
                lines.append(f"{staged} (new in the pending proposal)")
        header = f"Listing of {relative or '(workspace root)'}:"
        if truncated:
            lines.append("[listing truncated; list a subfolder]")
        return ToolResult(header + "\n" + ("\n".join(lines) if lines else "(empty)"), [relative] if relative else [],
                          truncated)

    def _find_files(self, pattern: str) -> ToolResult:
        if self.index is None:
            return ToolResult("No index is available.", error=True)
        names, truncated = self.index.files(str(pattern)[:200], self.settings.max_search_results)
        names += [p for p, c in self.overlay.files.items() if c is not None and pattern in p and p not in names]
        text = "\n".join(names) if names else "No matching files."
        if truncated:
            text += "\n[more matches exist; use a longer pattern]"
        return ToolResult(text, names[:20], truncated)

    def _search_text(self, query: str, path: str = "", whole_word: bool = False) -> ToolResult:
        if self.index is None:
            return ToolResult("No index is available.", error=True)
        within = paths.clean_relative(path or "", allow_empty=True)
        if within:
            paths.resolve(self.root, within, expect="dir")
        result = self.index.search(str(query), limit=self.settings.max_search_results,
                                   timeout=self.settings.tool_timeout_seconds, whole_word=bool(whole_word),
                                   within=within)
        if not result.hits:
            return ToolResult(f"No matches for {query!r}.")
        lines = [f"{p}:{n}: {t}" for p, n, t in result.hits]
        if result.truncated:
            lines.append("[more matches exist; refine the query or give a folder]")
        return ToolResult("\n".join(lines), sorted({p for p, _n, _t in result.hits})[:20], result.truncated)

    def _read_file(self, path: str) -> ToolResult:
        text, digest, pending = self._text_of(path)
        relative = paths.clean_relative(path)
        lines = text.splitlines()
        budget, shown = self.settings.max_read_bytes, []
        used = 0
        for line in lines:
            used += len(line.encode("utf-8")) + 1
            if used > budget:
                break
            shown.append(line)
        end = len(shown)
        evidence_id = self._record(relative, 1, end, digest, pending)
        label = " [PENDING PROPOSAL VERSION, not on disk]" if pending else ""
        header = f"{relative} lines 1-{end} of {len(lines)} (sha256 {digest[:12]}, evidence {evidence_id}){label}"
        body = self._numbered(shown, 1)
        truncated = end < len(lines)
        if truncated:
            body += f"\n[file continues to line {len(lines)}; use read_range with start={end + 1}]"
        return ToolResult(header + "\n" + body, [relative], truncated, new_evidence=1)

    def _read_range(self, path: str, start: int, end: int) -> ToolResult:
        text, digest, pending = self._text_of(path)
        relative = paths.clean_relative(path)
        lines = text.splitlines()
        start = max(1, int(start))
        end = min(len(lines), int(end), start + MAX_RANGE_LINES - 1)
        if start > len(lines):
            return ToolResult(f"{relative} has only {len(lines)} lines.", error=True)
        evidence_id = self._record(relative, start, end, digest, pending)
        label = " [PENDING PROPOSAL VERSION, not on disk]" if pending else ""
        header = f"{relative} lines {start}-{end} of {len(lines)} (sha256 {digest[:12]}, evidence {evidence_id}){label}"
        return ToolResult(header + "\n" + self._numbered(lines[start - 1:end], start), [relative], new_evidence=1)

    def _find_definition(self, symbol: str) -> ToolResult:
        if self.index is None:
            return ToolResult("No index is available.", error=True)
        symbol = str(symbol).strip()[:120]
        found = self.index.definitions(symbol)
        if not found:
            return ToolResult(f"No definition of {symbol!r} found by pattern; try search_text.")
        lines = [f"{p}:{n}" for p, n in found]
        return ToolResult("Approximate (pattern-based) definitions:\n" + "\n".join(lines),
                          sorted({p for p, _n in found})[:20])

    def _find_references(self, symbol: str) -> ToolResult:
        return self._search_text(str(symbol).strip()[:120], whole_word=True)

    def _get_diff(self) -> ToolResult:
        if not self.overlay.diff:
            return ToolResult("There is no pending proposal in this conversation.")
        return ToolResult("Pending proposal (not applied):\n" + self.overlay.diff)


_ALLOWED = {spec["name"]: set(spec["parameters"]["properties"]) for spec in TOOL_SPECS}


def _known(arguments: Dict, name: str) -> Dict:
    unknown = set(arguments) - _ALLOWED[name]
    if unknown:
        raise TypeError(f"unknown arguments {sorted(unknown)}")
    return arguments
