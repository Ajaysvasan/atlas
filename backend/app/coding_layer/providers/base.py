"""The provider-neutral contract every model adapter meets.

A turn opens one ModelSession; the engine asks it for the next Step, feeds
tool outcomes back, and may append a correction. Sessions keep the provider's
raw assistant content (thinking blocks, thought signatures) in memory for the
duration of the turn only, appended unchanged and never persisted; a new turn
starts a fresh provider conversation built from Atlas's own context.
History is append-only within a turn: earlier messages are never rewritten.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Protocol

from coding_layer.actions import Action

PROVIDERS = ("local", "anthropic", "openai", "gemini", "scripted")
HOSTED = ("anthropic", "openai", "gemini")
LABELS = {"local": "Local model", "anthropic": "Anthropic", "openai": "OpenAI", "gemini": "Google Gemini",
          "scripted": "Scripted test provider"}


@dataclass
class Step:
    actions: List[Action]
    text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cut_off: bool = False
    refused: bool = False
    model: str = ""                     # the model that actually answered (may differ after a server fallback)


@dataclass
class Outcome:
    call_id: str
    name: str
    text: str
    error: bool = False


@dataclass
class Limits:
    context_tokens: int                 # what this turn may send at most (already capped)
    output_tokens: int
    deadline: float                     # time.monotonic() by which the turn must end


@dataclass
class ModelInfo:
    model_id: str
    label: str
    context_tokens: int = 0
    output_tokens: int = 0
    extra: Dict = field(default_factory=dict)


class ModelSession(Protocol):
    def send(self) -> Step: ...

    def add_outcomes(self, outcomes: List[Outcome]) -> None: ...

    def add_user(self, text: str) -> None: ...

    def estimate(self) -> int: ...

    def abort(self) -> None: ...


class Provider(Protocol):
    name: str

    def open(self, system: str, user: str, tools: List[Dict], limits: Limits,
             cancelled: Callable[[], bool]) -> ModelSession: ...

    def context_tokens(self) -> int: ...

    def count(self, text: str) -> int: ...


def estimate_tokens(text: str) -> int:
    """A deliberately pessimistic estimate for providers whose tokenizer is not available locally."""
    return len(text) // 3 + 1
