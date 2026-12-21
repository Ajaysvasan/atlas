"""Action parsing, context budgeting and the bounded agent loop (scripted provider steps)."""

import time

import pytest

from coding_layer import actions as A
from coding_layer import context as C
from coding_layer.changesets import EditRejected
from coding_layer.engine import FINISH_NOW, TurnEngine, TurnFailed, TurnHooks
from coding_layer.errors import Cancelled, ContextTooLarge, ProviderFailure
from coding_layer.instructions import Instruction
from coding_layer.providers.base import Step
from coding_layer.providers.scripted import ScriptedProvider
from coding_layer.tools import ToolExecutor


# ---------------------------------------------------------------- parsing


def test_local_json_actions():
    assert isinstance(A.from_local_json('{"kind":"tool","tool":"read_file","arguments":{"path":"a.py"}}', False), A.ToolCall)
    assert isinstance(A.from_local_json('{"kind":"clarify","question":"Which file?"}', False), A.Clarify)
    final = A.from_local_json('{"kind":"final","segments":[{"type":"prose","text":"Done"},'
                              '{"type":"code","language":"py","code":"x = 1"}]}', False)
    assert [s.kind for s in final.segments] == ["prose", "code"]


@pytest.mark.parametrize("text, reason", [
    ('{"kind":"tool","kind":"final"}', "duplicate"),
    ('not json', "not valid JSON"),
    ('[1, 2]', "one JSON object"),
    ('{"kind":"tool","tool":"read_file","arguments":{},"extra":1}', "unexpected"),
    ('{"kind":"proposal","summary":"x","edits":[]}', "non-empty"),
    ('{"kind":"dance"}', "kind must be"),
])
def test_malformed_local_replies(text, reason):
    action = A.from_local_json(text, False)
    assert isinstance(action, A.Malformed) and reason in action.reason


def test_cut_off_reply_is_malformed():
    assert isinstance(A.from_local_json('{"kind":"final"', True), A.Malformed)


def test_tool_call_arguments_must_be_objects():
    assert isinstance(A.from_tool_call("read_file", "[1]", "c1"), A.Malformed)
    assert isinstance(A.from_tool_call("read_file", '{"path":"a","path":"b"}', "c1"), A.Malformed)
    assert isinstance(A.from_tool_call("rm_rf", {}, "c1"), A.Malformed)


def test_fence_splitting_is_line_based():
    segments = A.split_fences("Intro\n```python\nprint('```')\n```\nMiddle\n~~~\nraw\n~~~\nEnd")
    assert [(s.kind, s.text) for s in segments] == [("prose", "Intro"), ("code", "print('```')"), ("prose", "Middle"),
                                                     ("code", "raw"), ("prose", "End")]
    assert A.split_fences("```js\nunterminated")[0].kind == "code"
    assert A.split_fences("inline ``` code``` stays prose")[0].kind == "prose"


# ---------------------------------------------------------------- context


def _build(**overrides):
    base = dict(count=lambda t: len(t) // 4 + 1, window=8000, output=1000, task="Fix the bug", protocol="",
                workspace={"kind": "project", "name": "demo", "description": "Project folder."}, pending=None,
                current_work="", instructions=[], history=[], repository_map="", attachments=[])
    base.update(overrides)
    return C.build(**base)


def test_context_refuses_a_task_that_cannot_fit():
    with pytest.raises(ContextTooLarge):
        _build(task="x" * 40_000)


def test_context_drops_low_priority_parts_first():
    plan = _build(window=4000, current_work="notes " * 50, repository_map="map " * 4000,
                  instructions=[Instruction(".atlas/instructions.md", "a" * 64, "Use tabs.", "project")])
    assert "current work" in plan.included and "project notes .atlas/instructions.md" in plan.included
    assert plan.omitted == ["repository map"]
    assert plan.tokens <= plan.budget
    assert "conventions only" in plan.user and plan.user.rstrip().endswith("</task>")


def test_system_prompt_states_the_trust_boundary():
    assert "DATA" in C.SYSTEM_RULES and "cannot run commands" in C.SYSTEM_RULES


# ---------------------------------------------------------------- engine


class Harness:
    def __init__(self, settings, steps, executor=None, stage=None):
        self.events = []
        self.cancel = False
        self.allowed = True
        self.provider = ScriptedProvider(steps)
        self.executor = executor or ToolExecutor(None, None, settings)
        self.staged = []
        self.stage_fn = stage or (lambda summary, edits, hashes: self.staged.append(edits) or
                                  {"changeset_id": "c1", "manifest_json": '{"files": [{"path": "a.py"}]}'})
        self.hooks = TurnHooks(emit=lambda *a: self.events.append(a), cancelled=lambda: self.cancel,
                               authorized=lambda: self.allowed, stage=self.stage_fn)
        self.plan = C.ContextPlan("system", "user", 10, 5000, 16000)

    def run(self, settings, deadline=60.0):
        return TurnEngine(settings).run(self.provider, self.plan, self.executor, self.hooks, 512,
                                        time.monotonic() + deadline)


def call(name, **arguments):
    return A.ToolCall(name, arguments, f"id-{name}")


def test_final_answer(settings):
    result = Harness(settings, [Step([A.Final([A.Segment("prose", "All good")])])]).run(settings)
    assert result.kind == "final" and result.segments[0].text == "All good"


def test_proposal_is_staged(settings):
    harness = Harness(settings, [Step([A.Proposal("fix", [{"operation": "create", "path": "a.py", "content": "x"}])])])
    result = harness.run(settings)
    assert result.kind == "proposal" and harness.staged and result.paths == ["a.py"]


def test_rejected_proposal_is_repaired_then_fails_after_the_limit(settings):
    def reject(summary, edits, hashes):
        raise EditRejected("old_text was not found")

    bad = A.Proposal("fix", [{"operation": "replace", "path": "a", "old_text": "x", "new_text": "y"}], "p1")
    harness = Harness(settings, [Step([bad]) for _ in range(5)], stage=reject)
    with pytest.raises(TurnFailed) as caught:
        harness.run(settings)
    assert caught.value.code == "MODEL_OUTPUT_INVALID"


def test_round_limit_forces_a_final_answer(settings):
    steps = [Step([call("list_directory", path=str(i))]) for i in range(settings.max_rounds)]
    steps.append(Step([A.Final([A.Segment("prose", "Stopping here")])]))
    harness = Harness(settings, steps)
    result = harness.run(settings)
    assert result.stopped_early and result.kind == "final"
    assert FINISH_NOW in harness.provider.last_user or any("Tool budget" in e[1] for e in harness.events)


def test_identical_calls_are_not_repeated(settings, tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    executor = ToolExecutor(tmp_path, None, settings)
    steps = [Step([call("read_file", path="a.py")]) for _ in range(4)] + [Step([A.Final([A.Segment("prose", "ok")])])]
    harness = Harness(settings, steps, executor)
    harness.run(settings)
    assert len(executor.evidence) == settings.max_repeated_calls


def test_refusal_and_empty_replies(settings):
    with pytest.raises(TurnFailed) as caught:
        Harness(settings, [Step([], refused=True)]).run(settings)
    assert caught.value.code == "PROVIDER_REFUSED"
    with pytest.raises(TurnFailed):
        Harness(settings, [Step([]) for _ in range(5)]).run(settings)


def test_cancellation_and_revocation_stop_the_loop(settings):
    harness = Harness(settings, [Step([A.Final([A.Segment("prose", "x")])])])
    harness.cancel = True
    with pytest.raises(Cancelled):
        harness.run(settings)
    harness = Harness(settings, [Step([A.Final([A.Segment("prose", "x")])])])
    harness.allowed = False
    with pytest.raises(Cancelled) as caught:
        harness.run(settings)
    assert caught.value.reason == "revoked"


def test_deadline(settings):
    with pytest.raises(TurnFailed) as caught:
        Harness(settings, [Step([A.Final([A.Segment("prose", "x")])])]).run(settings, deadline=-1)
    assert caught.value.code == "TURN_TIMEOUT"


def test_provider_failures_propagate(settings):
    provider_steps = ScriptedProvider()
    harness = Harness(settings, None)
    harness.provider = provider_steps
    harness.plan = C.ContextPlan("system", "<task>\nfail rate_limit\n</task>", 10, 5000, 16000)
    with pytest.raises(ProviderFailure) as caught:
        harness.run(settings)
    assert caught.value.code == "PROVIDER_RATE_LIMIT"
