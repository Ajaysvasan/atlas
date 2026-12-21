"""CL-11: the bounded agent loop: ask the model, run read-only tools, stage a proposal, stop.

Bounds: model rounds, repairs of malformed output, identical repeated tool
calls, the turn deadline and the context budget. Cancellation, a revoked
credential or withdrawn consent are checked before every model call and
every tool. Ending states: an answer, a clarifying question, a staged
proposal, or a failure. Nothing here writes to the project.
"""

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List

from coding_layer import actions as A
from coding_layer.changesets import EditRejected
from coding_layer.errors import Cancelled, CodingError, ContextTooLarge
from coding_layer.providers.base import Limits, Outcome
from coding_layer.settings import CodingSettings
from coding_layer.tools import ToolExecutor
from config import get_logger

logger = get_logger(__name__)

FINISH_NOW = ("You have used the available tool budget for this turn. Do not call any more read tools. Respond now "
              "with propose_changes, ask_user or finish, based on what you have already read.")


class TurnFailed(CodingError):
    pass


@dataclass
class TurnResult:
    kind: str                           # final, clarify, proposal
    segments: List[A.Segment] = field(default_factory=list)
    changeset: Dict | None = None
    question: str = ""
    paths: List[str] = field(default_factory=list)
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    rounds: int = 0
    stopped_early: bool = False


@dataclass
class TurnHooks:
    emit: Callable[[str, str, str, List[str]], None]        # (type, text, status, paths)
    cancelled: Callable[[], bool]
    authorized: Callable[[], bool]                          # credential and consent still valid
    stage: Callable[[str, List[Dict], Dict[str, str]], Dict]  # (summary, edits, read hashes) -> changeset row
    on_session: Callable[[object], None] = lambda session: None


def _describe(call: A.ToolCall) -> str:
    args = call.arguments
    target = args.get("path") or args.get("query") or args.get("pattern") or args.get("symbol") or ""
    if call.name == "read_range":
        target = f"{args.get('path', '')} lines {args.get('start')}-{args.get('end')}"
    return f"{call.name.replace('_', ' ')} {str(target)[:120]}".strip()


class TurnEngine:
    def __init__(self, settings: CodingSettings) -> None:
        self.settings = settings

    def run(self, provider, plan, executor: ToolExecutor, hooks: TurnHooks, output_tokens: int,
            deadline: float) -> TurnResult:
        limits = Limits(plan.window, output_tokens, deadline)
        session = provider.open(plan.system, plan.user, A.ALL_TOOLS, limits, hooks.cancelled)
        hooks.on_session(session)
        result = TurnResult("final")
        seen: Counter = Counter()
        repairs = 0
        finishing = False
        touched: List[str] = []
        ceiling = int((plan.window - output_tokens) * 0.95)

        def guard() -> None:
            if hooks.cancelled():
                raise Cancelled("cancelled")
            if not hooks.authorized():
                raise Cancelled("revoked")
            if time.monotonic() > deadline:
                raise TurnFailed("The turn took longer than its time limit and was stopped.", code="TURN_TIMEOUT",
                                 status="DEADLINE_EXCEEDED")

        while True:
            guard()
            if not finishing and (result.rounds >= self.settings.max_rounds or session.estimate() > ceiling * 0.8):
                finishing = True
                result.stopped_early = True
                session.add_user(FINISH_NOW)
                hooks.emit("activity", "Tool budget reached; asking for a final answer", "GENERATING", [])
            elif finishing and session.estimate() > ceiling:
                raise ContextTooLarge("The conversation outgrew the model's context window before an answer.")
            if result.rounds >= self.settings.max_rounds + 2:
                raise TurnFailed("The model kept working past the round limit without answering.",
                                 code="ROUND_LIMIT", status="ABORTED")
            hooks.emit("status", "Waiting for the model", "GENERATING", [])
            step = session.send()
            guard()
            result.rounds += 1
            result.input_tokens += step.input_tokens
            result.output_tokens += step.output_tokens
            result.model = step.model or result.model
            if step.refused:
                raise TurnFailed("The provider declined to answer this request.", code="PROVIDER_REFUSED",
                                 status="FAILED_PRECONDITION")
            if not step.actions:
                repairs += 1
                if repairs > self.settings.max_repairs:
                    raise TurnFailed("The model did not produce a usable reply.", code="MODEL_OUTPUT_INVALID",
                                     status="ABORTED")
                session.add_user("Reply with a tool call, propose_changes, ask_user or finish.")
                continue
            outcomes: List[Outcome] = []
            corrections: List[str] = []
            for action in step.actions:
                if not isinstance(action, A.ToolCall):
                    continue
                key = action.name + json.dumps(action.arguments, sort_keys=True, default=str)
                seen[key] += 1
                if finishing:
                    outcomes.append(Outcome(action.call_id, action.name, "No more tools this turn; answer now.", True))
                    continue
                if seen[key] > self.settings.max_repeated_calls:
                    outcomes.append(Outcome(action.call_id, action.name,
                                            "You already made this exact call; use the earlier result.", True))
                    continue
                guard()
                hooks.emit("activity", _describe(action), "GENERATING", [])
                tool = executor.run(action.name, action.arguments)
                for path in tool.paths:
                    if path and path not in touched:
                        touched.append(path)
                if tool.paths:
                    hooks.emit("activity", f"{action.name.replace('_', ' ')} done", "GENERATING", tool.paths[:10])
                outcomes.append(Outcome(action.call_id, action.name, tool.text, tool.error))
            for action in step.actions:
                if isinstance(action, A.ToolCall):
                    continue
                if isinstance(action, A.Malformed):
                    repairs += 1
                    message = f"Your reply could not be used: {action.reason}. Try again."
                    if action.call_id:
                        outcomes.append(Outcome(action.call_id, "reply", message, True))
                    else:
                        corrections.append(message)
                elif isinstance(action, A.Proposal):
                    guard()
                    hooks.emit("activity", "Checking the proposed edits", "GENERATING", [])
                    try:
                        changeset = hooks.stage(action.summary, action.edits, executor.read_hashes)
                    except EditRejected as error:
                        repairs += 1
                        outcomes.append(Outcome(action.call_id, "propose_changes",
                                                f"Proposal rejected, nothing was staged: {error.message}", True))
                        continue
                    result.kind, result.changeset = "proposal", changeset
                    result.segments = [A.Segment("prose", action.summary)]
                    result.paths = touched + [p for p in self._changed(changeset) if p not in touched]
                    return result
                elif isinstance(action, A.Clarify):
                    result.kind, result.question = "clarify", action.question
                    result.segments = [A.Segment("prose", action.question)]
                    result.paths = touched
                    return result
                elif isinstance(action, A.Final):
                    result.kind, result.segments, result.paths = "final", action.segments, touched
                    return result
            if repairs > self.settings.max_repairs:
                raise TurnFailed("The model's replies kept failing validation.", code="MODEL_OUTPUT_INVALID",
                                 status="ABORTED")
            if outcomes:
                session.add_outcomes(outcomes)
            for message in corrections:
                session.add_user(message)

    @staticmethod
    def _changed(changeset: Dict) -> List[str]:
        manifest = json.loads(changeset["manifest_json"])
        return [e.get("new_path") or e["path"] for e in manifest["files"]]
