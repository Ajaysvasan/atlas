"""The local coding model: loaded on demand into its own llama.cpp instance, released when idle.

It is separate from the thinking pipeline's resident model (different
weights, its own lock), so coding never blocks or evicts thinking. Loading
checks free memory first, verifies the file against its download record and
runs a tiny smoke generation before the model is reported ready. Replies are
constrained by a JSON grammar to exactly one action object.
"""

import json
import threading
import time
from contextlib import contextmanager
from typing import Callable, Dict, Iterator, List

from coding_layer import actions as A
from coding_layer.downloads import DownloadManager
from coding_layer.errors import Cancelled, CodingError, ContextTooLarge, ModelUnavailable
from coding_layer.local_models import LocalModel, available_ram_gb
from coding_layer.providers.base import Limits, Outcome, Step
from config import get_logger

logger = get_logger(__name__)

TEMPLATE_TOKENS = 12                   # chat-template markers per message, not counted by tokenize()
LOCAL_TOOL_RESULT_CHARS = 9_000


def _default_loader(model: LocalModel, path: str, gpu_layers: int):
    from llama_cpp import Llama

    options = dict(model_path=path, n_ctx=model.context_tokens, n_threads=model.threads, seed=11, verbose=False)
    if gpu_layers:
        options["n_gpu_layers"] = gpu_layers
    return Llama(**options)


def _gpu_layers() -> int:
    try:
        from inference import devices

        return devices.gpu_layers(-1)
    except Exception:
        return 0


class LocalRuntime:
    def __init__(self, downloads: DownloadManager, idle_seconds: int,
                 loader: Callable = _default_loader, ram: Callable[[], float | None] = available_ram_gb) -> None:
        self.downloads = downloads
        self.idle_seconds = idle_seconds
        self.loader = loader
        self.ram = ram
        self.__lock = threading.RLock()
        self.__llm = None
        self.__key = ""
        self.__state = "unloaded"
        self.__message = ""
        self.__last_used = 0.0
        self.__in_use = 0
        self.__device = ""
        self.__timer: threading.Timer | None = None

    def status(self, model: LocalModel) -> Dict[str, str]:
        if self.__key == model.key and self.__state in ("ready", "loading"):
            return {"state": self.__state, "message": f"Loaded on {self.__device}" if self.__state == "ready" else "Loading"}
        if not self.downloads.installed(model):
            return {"state": "missing", "message": "Not downloaded."}
        if self.__key == model.key and self.__state == "failed":
            return {"state": "failed", "message": self.__message}
        return {"state": "downloaded", "message": "Downloaded and verified; loads on first use."}

    @contextmanager
    def acquire(self, model: LocalModel) -> Iterator[object]:
        with self.__lock:
            if self.__llm is None or self.__key != model.key:
                self._load(model)
            self.__in_use += 1
            try:
                yield self.__llm
            finally:
                self.__in_use -= 1
                self.__last_used = time.monotonic()
                self._schedule_release()

    def _load(self, model: LocalModel) -> None:
        self.release()
        if not self.downloads.installed(model):
            raise ModelUnavailable("The local coding model is not downloaded (or failed verification). "
                                   "Download it in Coding settings.")
        free = self.ram()
        if free is not None and free < model.min_available_ram_gb:
            raise ModelUnavailable(f"Not enough free memory to load the local coding model: {free:.1f} GiB free, "
                                   f"about {model.min_available_ram_gb:.1f} GiB needed. Close other programs or "
                                   "use a hosted provider.")
        self.__state, self.__key = "loading", model.key
        layers = _gpu_layers()
        try:
            llm = self.loader(model, str(self.downloads.final_path(model)), layers)
            smoke = llm.create_chat_completion(messages=[{"role": "user", "content": "Reply with: ok"}],
                                               max_tokens=4, temperature=0.0)
            if not isinstance(smoke, dict) or "choices" not in smoke:
                raise RuntimeError("smoke generation returned nothing")
        except Exception as error:
            self.__state, self.__message, self.__llm = "failed", "The local model failed to load.", None
            logger.warning("Local coding model failed to load: %s", error.__class__.__name__)
            raise ModelUnavailable("The local coding model failed to load on this machine.") from None
        self.__llm, self.__state = llm, "ready"
        self.__device = "GPU (all layers offloaded)" if layers else "CPU"
        logger.info("Local coding model %s loaded on %s", model.key, self.__device)

    def _schedule_release(self) -> None:
        if self.__timer is not None:
            self.__timer.cancel()
        self.__timer = threading.Timer(self.idle_seconds, self._release_if_idle)
        self.__timer.daemon = True
        self.__timer.start()

    def _release_if_idle(self) -> None:
        with self.__lock:
            if self.__in_use == 0 and time.monotonic() - self.__last_used >= self.idle_seconds - 1:
                logger.info("Releasing the idle local coding model")
                self.release()

    def release(self) -> None:
        with self.__lock:
            llm, self.__llm = self.__llm, None
            if self.__state != "failed":
                self.__state = "unloaded"
            if llm is not None:
                close = getattr(llm, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass


class LocalSession:
    def __init__(self, runtime: LocalRuntime, model: LocalModel, system: str, user: str, limits: Limits,
                 cancelled: Callable[[], bool], counter: Callable[[str], int]) -> None:
        self.runtime, self.model, self.limits, self.cancelled, self.counter = runtime, model, limits, cancelled, counter
        self.messages: List[Dict] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        self.round = 0
        self.size = counter(system) + counter(user) + 2 * TEMPLATE_TOKENS

    def send(self) -> Step:
        self.round += 1
        if self.size + self.limits.output_tokens > self.model.context_tokens:
            raise ContextTooLarge("The conversation no longer fits the local model's context window.")
        prompt_tokens = self.size
        pieces: List[str] = []
        finish = None
        # Streamed so cancellation and the deadline stop generation between tokens: create_chat_completion takes
        # no stopping_criteria, and a stream that is closed early stops llama.cpp at once.
        with self.runtime.acquire(self.model) as llm:
            stream = llm.create_chat_completion(
                messages=self.messages, max_tokens=self.limits.output_tokens, temperature=0.2,
                response_format={"type": "json_object", "schema": A.LOCAL_SCHEMA}, stream=True)
            try:
                for chunk in stream:
                    if self.cancelled() or time.monotonic() > self.limits.deadline:
                        break
                    choice = chunk["choices"][0]
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        pieces.append(piece)
                    finish = choice.get("finish_reason") or finish
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
        if self.cancelled():
            raise Cancelled()
        if finish is None:
            raise CodingError("The turn took longer than its time limit and was stopped.", code="TURN_TIMEOUT",
                              status="DEADLINE_EXCEEDED")
        text = "".join(pieces).strip()
        self.messages.append({"role": "assistant", "content": text})
        completion_tokens = len(pieces)          # one streamed chunk per generated token
        self.size += completion_tokens + TEMPLATE_TOKENS
        cut_off = finish == "length"
        action = A.from_local_json(text, cut_off)
        action.call_id = f"local_{self.round}"
        return Step([action], "", prompt_tokens, completion_tokens, cut_off, model=self.model.key)

    def add_outcomes(self, outcomes: List[Outcome]) -> None:
        parts = []
        for outcome in outcomes:
            body = outcome.text if len(outcome.text) <= LOCAL_TOOL_RESULT_CHARS else \
                outcome.text[:LOCAL_TOOL_RESULT_CHARS] + "\n[cut to fit the local model; read a narrower range]"
            parts.append(f"{'Error from' if outcome.error else 'Result of'} {outcome.name}:\n{body}")
        self.add_user("\n\n".join(parts) + "\n\nReply with the next single JSON action.")

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})
        self.size += self.counter(text) + TEMPLATE_TOKENS

    def estimate(self) -> int:
        return self.size

    def abort(self) -> None:
        pass                             # send() checks cancellation between streamed tokens


class LocalProvider:
    name = "local"

    def __init__(self, runtime: LocalRuntime, model: LocalModel) -> None:
        self.runtime = runtime
        self.model = model

    def open(self, system: str, user: str, tools: List[Dict], limits: Limits, cancelled) -> LocalSession:
        return LocalSession(self.runtime, self.model, system, user, limits, cancelled, self.count)

    def context_tokens(self) -> int:
        return self.model.context_tokens

    def count(self, text: str) -> int:
        """A pessimistic estimate (about 3 characters a token; Qwen averages closer to 3.5 on code)."""
        return len(text) // 3 + 1


LOCAL_PROTOCOL = """Reply with exactly one JSON object and nothing else. Choose one kind:
{"kind": "tool", "tool": "<tool name>", "arguments": {...}}
{"kind": "proposal", "summary": "...", "edits": [ ...edit objects... ]}
{"kind": "clarify", "question": "..."}
{"kind": "final", "segments": [{"type": "prose", "text": "..."}, {"type": "code", "language": "python", "code": "..."}]}

Edit objects:
{"operation": "replace", "path": "src/a.py", "old_text": "exact unique text", "new_text": "replacement"}
{"operation": "create", "path": "src/new.py", "content": "whole file"}
{"operation": "delete", "path": "old.py"}
{"operation": "rename", "path": "a.py", "new_path": "b.py"}

Tools:
""" + "\n".join(f"- {t['name']}({', '.join(t['parameters']['properties'])}): {t['description']}" for t in A.TOOL_SPECS)


def tool_list_json() -> str:
    return json.dumps([t["name"] for t in A.TOOL_SPECS])
