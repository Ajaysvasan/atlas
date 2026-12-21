"""A deterministic, offline provider for tests and the cross-stack check. Never a real model.

It is available only when ATLAS_CODING_TEST_PROVIDER=1. It either replays
steps a test gave it, or follows simple directives in the task so an
end-to-end run can exercise every layer without weights or keys:

  read <path>                       read_file
  search <text>                     search_text
  replace "<old>" with "<new>" in <path>
  create <path> with "<content>"
  delete <path>
  ask <question>
  fail <category>                   raise that provider failure
  slow <seconds>                    sleep in small steps (to test cancellation)

Anything else ends with a prose answer describing what it read.
"""

import re
import time
from typing import Callable, Dict, List

from coding_layer.actions import Clarify, Final, Proposal, Segment, ToolCall
from coding_layer.errors import ProviderFailure
from coding_layer.providers.base import Limits, ModelInfo, Outcome, Step, estimate_tokens

SCRIPTED_MODEL = "scripted-v1"
_REPLACE = re.compile(r'replace\s+"((?:[^"\\]|\\.)*)"\s+with\s+"((?:[^"\\]|\\.)*)"\s+in\s+(\S+)', re.S)
_CREATE = re.compile(r'create\s+(\S+)\s+with\s+"((?:[^"\\]|\\.)*)"', re.S)


def _unescape(text: str) -> str:
    return text.replace('\\"', '"').replace("\\n", "\n")


class ScriptedSession:
    def __init__(self, user: str, steps: List[Step] | None, cancelled: Callable[[], bool]) -> None:
        self.user = user
        self.steps = list(steps) if steps is not None else None
        self.cancelled = cancelled
        self.outcomes: List[Outcome] = []
        self.corrections: List[str] = []
        self.round = 0
        self.size = estimate_tokens(user)
        self.plan = self._plan(self._task(user)) if steps is None else []

    @staticmethod
    def _task(user: str) -> str:
        match = re.search(r"<task>\n(.*?)\n</task>", user, re.S)
        return match.group(1) if match else user

    def _plan(self, task: str) -> List:
        plan: List = []
        lowered = task.strip()
        slow = re.search(r"\bslow\s+(\d+(?:\.\d+)?)", lowered)
        if slow:
            plan.append(("slow", float(slow.group(1))))
        failure = re.search(r"\bfail\s+(\w+)", lowered)
        if failure:
            plan.append(("fail", failure.group(1)))
            return plan
        question = re.search(r"\bask\s+(.+)", lowered)
        if question:
            plan.append(Clarify(question.group(1).strip()))
            return plan
        for path in re.findall(r"\bread\s+(\S+)", lowered):
            plan.append(ToolCall("read_file", {"path": path}))
        for text in re.findall(r'\bsearch\s+"([^"]+)"', lowered):
            plan.append(ToolCall("search_text", {"query": text}))
        edits = []
        for old, new, path in _REPLACE.findall(lowered):
            if not any(isinstance(p, ToolCall) and p.arguments.get("path") == path for p in plan):
                plan.append(ToolCall("read_file", {"path": path}))
            edits.append({"operation": "replace", "path": path, "old_text": _unescape(old), "new_text": _unescape(new)})
        for path, content in _CREATE.findall(lowered):
            edits.append({"operation": "create", "path": path, "content": _unescape(content)})
        for path in re.findall(r"\bdelete\s+(\S+)", lowered):
            if not any(isinstance(p, ToolCall) and p.arguments.get("path") == path for p in plan):
                plan.append(ToolCall("read_file", {"path": path}))
            edits.append({"operation": "delete", "path": path})
        if edits:
            plan.append(Proposal("Scripted proposal: " + ", ".join(e["operation"] + " " + e["path"] for e in edits), edits))
        return plan

    def send(self) -> Step:
        self.round += 1
        if self.steps is not None:
            if not self.steps:
                return Step([Final([Segment("prose", "Script exhausted.")])], model=SCRIPTED_MODEL)
            return self.steps.pop(0)
        while self.plan:
            item = self.plan.pop(0)
            if isinstance(item, tuple) and item[0] == "slow":
                end = time.monotonic() + item[1]
                while time.monotonic() < end:
                    if self.cancelled():
                        break
                    time.sleep(0.05)
                continue
            if isinstance(item, tuple) and item[0] == "fail":
                raise ProviderFailure(item[1] if item[1] in ("auth", "rate_limit", "timeout", "network", "model",
                                                             "context", "entitlement") else "provider", retry_after=5)
            item.call_id = f"call_{self.round}"
            return Step([item], input_tokens=self.size, output_tokens=20, model=SCRIPTED_MODEL)
        lines = ["Scripted answer (deterministic test provider, not a language model)."]
        for outcome in self.outcomes:
            first = outcome.text.splitlines()[0] if outcome.text else ""
            lines.append(f"- {outcome.name}: {first[:160]}")
        if self.corrections:
            lines.append(f"Corrections received: {len(self.corrections)}")
        return Step([Final([Segment("prose", "\n".join(lines))])], input_tokens=self.size, output_tokens=40,
                    model=SCRIPTED_MODEL)

    def add_outcomes(self, outcomes: List[Outcome]) -> None:
        self.outcomes.extend(outcomes)
        self.size += sum(estimate_tokens(o.text) for o in outcomes)

    def add_user(self, text: str) -> None:
        self.corrections.append(text)
        self.size += estimate_tokens(text)

    def estimate(self) -> int:
        return self.size

    def abort(self) -> None:
        pass


class ScriptedProvider:
    name = "scripted"

    def __init__(self, steps: List[Step] | None = None, context: int = 32_000) -> None:
        self.steps = steps
        self.context = context
        self.last_system = ""
        self.last_user = ""

    def open(self, system: str, user: str, tools: List[Dict], limits: Limits, cancelled) -> ScriptedSession:
        self.last_system, self.last_user = system, user
        return ScriptedSession(user, self.steps, cancelled)

    def context_tokens(self) -> int:
        return self.context

    def count(self, text: str) -> int:
        return estimate_tokens(text)

    @staticmethod
    def models() -> List[ModelInfo]:
        return [ModelInfo(SCRIPTED_MODEL, "Scripted test provider (offline, deterministic)", 32_000, 2_048)]
