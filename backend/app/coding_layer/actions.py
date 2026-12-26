"""CL-11: provider output translated into one validated, typed action, or a reason it is malformed.

Hosted adapters return native tool calls; the local model returns one JSON
object constrained by a grammar. Both land here and become the same actions.
A final answer is kept as ordered segments (prose, code) taken from the
model's structured `finish` call; a plain-text reply is split on Markdown code
fences by a line-based parser, never by deleting matches with a regex.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List

from coding_layer.tools import TOOL_NAMES, TOOL_SPECS

MAX_TEXT = 40_000


@dataclass
class ToolCall:
    name: str
    arguments: Dict[str, Any]
    call_id: str = ""


@dataclass
class Proposal:
    summary: str
    edits: List[Dict[str, Any]]
    call_id: str = ""


@dataclass
class Clarify:
    question: str
    call_id: str = ""


@dataclass
class Segment:
    kind: str                           # prose or code
    text: str
    language: str = ""


@dataclass
class Final:
    segments: List[Segment]
    call_id: str = ""

    @property
    def prose(self) -> str:
        return "\n\n".join(s.text for s in self.segments if s.kind == "prose").strip()


@dataclass
class Malformed:
    reason: str
    call_id: str = ""


Action = ToolCall | Proposal | Clarify | Final | Malformed

EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "operation": {"type": "string", "enum": ["create", "replace", "delete", "rename"]},
        "path": {"type": "string", "description": "Workspace-relative path."},
        "source_ref": {"type": "string", "description": "Evidence id of the read this edit is based on."},
        "old_text": {"type": "string", "description": "replace: exact, unique text from the file."},
        "new_text": {"type": "string", "description": "replace: the text that takes its place."},
        "content": {"type": "string", "description": "create: the complete new file."},
        "new_path": {"type": "string", "description": "rename: the new relative path."},
    },
    "required": ["operation", "path"],
}
SEGMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": ["prose", "code"]},
        "text": {"type": "string", "description": "prose: Markdown text without code blocks."},
        "language": {"type": "string"},
        "code": {"type": "string", "description": "code: the code, without fences."},
    },
    "required": ["type"],
}
ACTION_TOOLS: List[Dict] = [
    {"name": "propose_changes",
     "description": "Propose edits for the user to review. Nothing is written until the user applies them.",
     "parameters": {"type": "object", "properties": {
         "summary": {"type": "string", "description": "One or two sentences on what the edits do."},
         "edits": {"type": "array", "items": EDIT_SCHEMA}}, "required": ["summary", "edits"]}},
    {"name": "ask_user", "description": "Ask the user one specific clarifying question and stop.",
     "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}},
    {"name": "finish", "description": "Give the final answer as ordered prose and code segments.",
     "parameters": {"type": "object", "properties": {"segments": {"type": "array", "items": SEGMENT_SCHEMA}},
                    "required": ["segments"]}},
]
ALL_TOOLS: List[Dict] = TOOL_SPECS + ACTION_TOOLS

# The local model's whole reply: one object, one action.
LOCAL_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["tool", "proposal", "clarify", "final"]},
        "tool": {"type": "string", "enum": sorted(TOOL_NAMES)},
        "arguments": {"type": "object"},
        "summary": {"type": "string"},
        "edits": {"type": "array", "items": EDIT_SCHEMA},
        "question": {"type": "string"},
        "segments": {"type": "array", "items": SEGMENT_SCHEMA},
    },
    "required": ["kind"],
}


class DuplicateKey(ValueError):
    pass


def _no_duplicates(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise DuplicateKey(key)
        seen[key] = value
    return seen


def loads_strict(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_no_duplicates)


def from_tool_call(name: str, arguments: Any, call_id: str = "") -> Action:
    """A native tool call (already decoded, or a JSON string) as an action."""
    if isinstance(arguments, str):
        try:
            arguments = loads_strict(arguments or "{}")
        except (ValueError, DuplicateKey) as error:
            return Malformed(f"the arguments of {name} are not valid JSON ({error.__class__.__name__})", call_id)
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return Malformed(f"the arguments of {name} must be an object", call_id)
    if name in TOOL_NAMES:
        return ToolCall(name, arguments, call_id)
    if name == "propose_changes":
        return _proposal(arguments, call_id)
    if name == "ask_user":
        question = arguments.get("question")
        if not isinstance(question, str) or not question.strip() or set(arguments) - {"question"}:
            return Malformed("ask_user needs exactly one non-empty question", call_id)
        return Clarify(question.strip()[:2000], call_id)
    if name == "finish":
        return _final(arguments.get("segments"), call_id, extra=set(arguments) - {"segments"})
    return Malformed(f"unknown tool {name!r}", call_id)


def from_local_json(text: str, cut_off: bool) -> Action:
    if cut_off:
        return Malformed("the reply was cut off before it finished; answer more briefly")
    try:
        data = loads_strict(text)
    except DuplicateKey as error:
        return Malformed(f"duplicate key {error} in the reply")
    except ValueError:
        return Malformed("the reply is not valid JSON")
    if not isinstance(data, dict):
        return Malformed("the reply must be one JSON object")
    kind = data.get("kind")
    allowed = {"tool": {"kind", "tool", "arguments"}, "proposal": {"kind", "summary", "edits"},
               "clarify": {"kind", "question"}, "final": {"kind", "segments"}}
    if kind not in allowed:
        return Malformed("kind must be tool, proposal, clarify or final")
    extra = set(data) - allowed[kind]
    if extra:
        return Malformed(f"unexpected fields for {kind}: {sorted(extra)}")
    if kind == "tool":
        return from_tool_call(str(data.get("tool", "")), data.get("arguments") or {})
    if kind == "proposal":
        return _proposal({"summary": data.get("summary", ""), "edits": data.get("edits")}, "")
    if kind == "clarify":
        return from_tool_call("ask_user", {"question": data.get("question", "")})
    return _final(data.get("segments"), "")


def _proposal(arguments: Dict, call_id: str) -> Action:
    extra = set(arguments) - {"summary", "edits"}
    if extra:
        return Malformed(f"propose_changes got unexpected fields {sorted(extra)}", call_id)
    edits = arguments.get("edits")
    if not isinstance(edits, list) or not edits or not all(isinstance(e, dict) for e in edits):
        return Malformed("propose_changes needs a non-empty list of edit objects", call_id)
    summary = arguments.get("summary")
    if not isinstance(summary, str):
        return Malformed("propose_changes needs a summary", call_id)
    return Proposal(summary.strip()[:2000], edits, call_id)


def _final(raw: Any, call_id: str, extra: set | None = None) -> Action:
    if extra:
        return Malformed(f"finish got unexpected fields {sorted(extra)}", call_id)
    if not isinstance(raw, list) or not raw:
        return Malformed("finish needs a non-empty list of segments", call_id)
    segments = []
    for item in raw:
        if not isinstance(item, dict) or item.get("type") not in ("prose", "code"):
            return Malformed("each segment needs type prose or code", call_id)
        if item["type"] == "prose":
            text = item.get("text")
            if not isinstance(text, str):
                return Malformed("a prose segment needs text", call_id)
            segments.extend(split_fences(text))
        else:
            code = item.get("code", item.get("text"))
            if not isinstance(code, str):
                return Malformed("a code segment needs code", call_id)
            segments.append(Segment("code", code[:MAX_TEXT], str(item.get("language", ""))[:40]))
    return Final([s for s in segments if s.text.strip()] or [Segment("prose", "(no answer)")], call_id)


def final_from_text(text: str) -> Final:
    return Final(split_fences(text) or [Segment("prose", "(no answer)")])


def split_fences(text: str) -> List[Segment]:
    """Markdown text as ordered prose and code segments, by CommonMark fence lines (``` or ~~~)."""
    segments: List[Segment] = []
    prose: List[str] = []
    code: List[str] = []
    fence = ""
    language = ""
    for line in text[:MAX_TEXT].splitlines():
        stripped = line.lstrip(" ")
        indent = len(line) - len(stripped)
        if not fence:
            marker = stripped[:3]
            if indent <= 3 and marker in ("```", "~~~"):
                run = len(stripped) - len(stripped.lstrip(marker[0]))
                info = stripped[run:].strip()
                if marker[0] == "`" and "`" in info:
                    prose.append(line)
                    continue
                if prose and "\n".join(prose).strip():
                    segments.append(Segment("prose", "\n".join(prose).strip()))
                prose = []
                fence, language = marker[0] * run, info.split(" ")[0][:40] if info else ""
                continue
            prose.append(line)
        else:
            if indent <= 3 and stripped.startswith(fence) and not stripped.lstrip(fence[0]).strip():
                segments.append(Segment("code", "\n".join(code), language))
                code, fence, language = [], "", ""
                continue
            code.append(line)
    if fence:
        segments.append(Segment("code", "\n".join(code), language))
    if prose and "\n".join(prose).strip():
        segments.append(Segment("prose", "\n".join(prose).strip()))
    return segments
