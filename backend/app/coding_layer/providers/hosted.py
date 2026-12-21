"""Anthropic, OpenAI and Gemini adapters: native tool calling, fixed origins, no SDK retries.

Each adapter is built per turn from a key the backend opened for that turn;
the key lives only in the SDK client object and is never logged, persisted
in a transcript, or put in an exception. The base URL is always the approved
origin, so an environment variable cannot redirect a key elsewhere. Retries
are off: a turn decides itself whether a failure is worth repeating. Errors
become a category (auth, entitlement, rate_limit, timeout, network, model,
context, provider); the provider's own message text is never passed on.
"""

import json
import time
from typing import Callable, Dict, List

from coding_layer import actions as A
from coding_layer.errors import ProviderFailure
from coding_layer.providers.base import Limits, ModelInfo, Outcome, Step, estimate_tokens
from config import get_logger

logger = get_logger(__name__)

ORIGINS = {
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/",
}
# Gemini's suggestion when it retired gemini-2.5-pro for new keys (a 404 on generation, though listing still shows it).
DEFAULT_MODELS = {"anthropic": "claude-opus-5-5", "openai": "gpt-5", "gemini": "gemini-3.8-flash"}
OVERLOADED_RETRY_SECONDS = 30
DEFAULT_CONTEXT = 128_000
REQUEST_TIMEOUT = 300.0
# Anthropic models that accept the server-side refusal fallback (beta). The model that
# actually answered is reported back in Step.model and shown in the run's events.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODELS = ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")
_OPENAI_SKIP = ("audio", "realtime", "tts", "transcribe", "image", "embedding", "search", "dall-e", "whisper",
                "moderation", "codex-mini", "computer-use", "babbage", "davinci", "instruct")
_GEMINI_SKIP = ("image", "banana", "tts", "audio", "embedding")


def _retry_after(error) -> int | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or {}
    try:
        value = headers.get("retry-after")
        return max(1, min(3600, int(float(value)))) if value else None
    except (TypeError, ValueError):
        return None


def classify(provider: str, error: BaseException) -> ProviderFailure:
    """Maps an SDK exception to a category without reading or keeping its message."""
    name = error.__class__.__name__
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    category = "provider"
    if name in ("AuthenticationError",) or status == 401:
        category = "auth"
    elif name == "PermissionDeniedError" or status == 403:
        category = "entitlement"
    elif name == "NotFoundError" or status == 404:
        category = "model"
    elif name == "RateLimitError" or status == 429:
        category = "rate_limit"
        body = getattr(error, "body", None) or getattr(error, "details", None)
        if isinstance(body, dict) and "insufficient_quota" in json.dumps(body)[:2000]:
            category = "entitlement"
    elif name == "OverloadedError" or status in (503, 529):
        category = "overloaded"
    elif name in ("APITimeoutError", "ReadTimeout", "ConnectTimeout", "TimeoutException", "WriteTimeout",
                  "PoolTimeout") or "Timeout" in name or status in (408, 504):
        category = "timeout"
    elif name in ("APIConnectionError", "ConnectError", "NetworkError", "RemoteProtocolError") or "Connect" in name:
        category = "network"
    elif status == 400 or name == "BadRequestError":
        detail = ""
        try:
            detail = json.dumps(getattr(error, "body", None) or getattr(error, "details", None) or "")[:4000].lower()
        except (TypeError, ValueError):
            pass
        if "api_key_invalid" in detail or "api key not valid" in detail:
            category = "auth"
        elif "too long" in detail or "context" in detail or "token" in detail and "exceed" in detail:
            category = "context"
        else:
            category = "provider"
    elif status == 413:
        category = "context"
    logger.warning("%s request failed: %s (status %s) -> %s", provider, name, status, category)
    retry_after = None
    if category == "rate_limit":
        retry_after = _retry_after(error)
    elif category == "overloaded":
        retry_after = _retry_after(error) or OVERLOADED_RETRY_SECONDS
    return ProviderFailure(category, retry_after=retry_after)


# ====================================================================== Anthropic


class AnthropicSession:
    def __init__(self, client, model: str, system: str, user: str, tools: List[Dict], limits: Limits,
                 cancelled: Callable[[], bool]) -> None:
        self.client, self.model, self.system, self.limits, self.cancelled = client, model, system, limits, cancelled
        self.tools = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]
        self.messages: List = [{"role": "user", "content": user}]
        self.size = estimate_tokens(system) + estimate_tokens(user) + estimate_tokens(json.dumps(self.tools))
        self.pending_results: List[Dict] = []

    def send(self) -> Step:
        self._flush()
        timeout = max(5.0, min(REQUEST_TIMEOUT, self.limits.deadline - time.monotonic()))
        request = dict(model=self.model, max_tokens=self.limits.output_tokens, system=self.system,
                       messages=self.messages, tools=self.tools, timeout=timeout)
        try:
            if self.model in FALLBACK_MODELS:
                response = self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **request)
            else:
                response = self.client.messages.create(**request)
        except Exception as error:
            raise classify("anthropic", error) from None
        # Appended unchanged: thinking blocks must come back exactly as they were produced.
        self.messages.append({"role": "assistant", "content": response.content})
        texts, found = [], []
        for block in response.content:
            kind = getattr(block, "type", "")
            if kind == "text":
                texts.append(block.text)
            elif kind == "tool_use":
                found.append(A.from_tool_call(block.name, block.input, block.id))
        cut_off = response.stop_reason == "max_tokens"
        if cut_off:
            found = [A.Malformed("the reply was cut off; use fewer, smaller steps", a.call_id) for a in found]
        if not found and texts and not cut_off:
            found = [A.final_from_text("\n".join(texts))]
        usage = getattr(response, "usage", None)
        self.size = (getattr(usage, "input_tokens", 0) or 0) + (getattr(usage, "output_tokens", 0) or 0) or self.size
        return Step(found, "\n".join(texts), getattr(usage, "input_tokens", 0) or 0,
                    getattr(usage, "output_tokens", 0) or 0, cut_off, response.stop_reason == "refusal",
                    str(getattr(response, "model", self.model)))

    def _flush(self) -> None:
        if self.pending_results:
            self.messages.append({"role": "user", "content": self.pending_results})
            self.pending_results = []

    def add_outcomes(self, outcomes: List[Outcome]) -> None:
        for outcome in outcomes:
            self.pending_results.append({"type": "tool_result", "tool_use_id": outcome.call_id,
                                         "content": outcome.text, "is_error": outcome.error})
            self.size += estimate_tokens(outcome.text)

    def add_user(self, text: str) -> None:
        if self.pending_results:
            self.pending_results.append({"type": "text", "text": text})
        else:
            self.messages.append({"role": "user", "content": text})
        self.size += estimate_tokens(text)

    def estimate(self) -> int:
        return self.size + sum(estimate_tokens(r.get("content", r.get("text", ""))) for r in self.pending_results)

    def abort(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass


# ====================================================================== OpenAI


class OpenAISession:
    def __init__(self, client, model: str, system: str, user: str, tools: List[Dict], limits: Limits,
                 cancelled: Callable[[], bool]) -> None:
        self.client, self.model, self.limits, self.cancelled = client, model, limits, cancelled
        self.tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                        "parameters": t["parameters"]}} for t in tools]
        self.messages: List[Dict] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        self.size = estimate_tokens(system) + estimate_tokens(user) + estimate_tokens(json.dumps(self.tools))

    def send(self) -> Step:
        timeout = max(5.0, min(REQUEST_TIMEOUT, self.limits.deadline - time.monotonic()))
        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=self.messages, tools=self.tools,
                max_completion_tokens=self.limits.output_tokens, timeout=timeout)
        except Exception as error:
            raise classify("openai", error) from None
        choice = response.choices[0]
        message = choice.message
        calls = list(message.tool_calls or [])
        entry: Dict = {"role": "assistant", "content": message.content or ""}
        if calls:
            entry["tool_calls"] = [{"id": c.id, "type": "function",
                                    "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                   for c in calls]
        self.messages.append(entry)
        cut_off = choice.finish_reason == "length"
        found = [A.from_tool_call(c.function.name, c.function.arguments, c.id) for c in calls]
        if cut_off:
            found = [A.Malformed("the reply was cut off; use fewer, smaller steps", a.call_id) for a in found]
        text = message.content or ""
        if not found and text and not cut_off:
            found = [A.final_from_text(text)]
        usage = getattr(response, "usage", None)
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        completion = getattr(usage, "completion_tokens", 0) or 0
        self.size = prompt + completion or self.size
        refused = choice.finish_reason == "content_filter" or bool(getattr(message, "refusal", None))
        return Step(found, text, prompt, completion, cut_off, refused, str(getattr(response, "model", self.model)))

    def add_outcomes(self, outcomes: List[Outcome]) -> None:
        for outcome in outcomes:
            content = ("ERROR: " if outcome.error else "") + outcome.text
            self.messages.append({"role": "tool", "tool_call_id": outcome.call_id, "content": content})
            self.size += estimate_tokens(content)

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})
        self.size += estimate_tokens(text)

    def estimate(self) -> int:
        return self.size

    def abort(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass


# ====================================================================== Gemini


class GeminiSession:
    _REFUSED = ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "LANGUAGE")

    def __init__(self, client, model: str, system: str, user: str, tools: List[Dict], limits: Limits,
                 cancelled: Callable[[], bool]) -> None:
        from google.genai import types

        self.types = types
        self.client, self.model, self.limits, self.cancelled = client, model, limits, cancelled
        declarations = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                                  parameters_json_schema=t["parameters"]) for t in tools]
        self.config = types.GenerateContentConfig(
            system_instruction=system, tools=[types.Tool(function_declarations=declarations)],
            max_output_tokens=limits.output_tokens,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        self.contents: List = [types.Content(role="user", parts=[types.Part(text=user)])]
        self.pending: List = []
        self.size = estimate_tokens(system) + estimate_tokens(user) + estimate_tokens(json.dumps(tools))

    def send(self) -> Step:
        types = self.types
        if self.pending:
            self.contents.append(types.Content(role="user", parts=self.pending))
            self.pending = []
        try:
            response = self.client.models.generate_content(model=self.model, contents=self.contents,
                                                           config=self.config)
        except Exception as error:
            raise classify("gemini", error) from None
        candidates = response.candidates or []
        if not candidates or candidates[0].content is None:
            blocked = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
            return Step([], "", refused=bool(blocked), model=self.model)
        candidate = candidates[0]
        # Appended unchanged so thought signatures survive to the next request in this turn.
        self.contents.append(candidate.content)
        texts, found = [], []
        for part in candidate.content.parts or []:
            if part.function_call is not None:
                call = part.function_call
                found.append(A.from_tool_call(call.name or "", dict(call.args or {}), call.id or call.name or ""))
            elif part.text and not part.thought:
                texts.append(part.text)
        reason = str(getattr(candidate.finish_reason, "name", candidate.finish_reason) or "")
        cut_off = reason == "MAX_TOKENS"
        if cut_off:
            found = [A.Malformed("the reply was cut off; use fewer, smaller steps", a.call_id) for a in found]
        if reason == "MALFORMED_FUNCTION_CALL" and not found:
            found = [A.Malformed("the tool call was malformed")]
        if not found and texts and not cut_off:
            found = [A.final_from_text("\n".join(texts))]
        usage = response.usage_metadata
        prompt = getattr(usage, "prompt_token_count", 0) or 0
        completion = (getattr(usage, "candidates_token_count", 0) or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)
        self.size = prompt + completion or self.size
        return Step(found, "\n".join(texts), prompt, completion, cut_off, reason in self._REFUSED,
                    str(getattr(response, "model_version", None) or self.model))

    def add_outcomes(self, outcomes: List[Outcome]) -> None:
        for outcome in outcomes:
            body = {"error": outcome.text} if outcome.error else {"output": outcome.text}
            call_id = outcome.call_id if outcome.call_id != outcome.name else None
            self.pending.append(self.types.Part.from_function_response(name=outcome.name, response=body, id=call_id))
            self.size += estimate_tokens(outcome.text)

    def add_user(self, text: str) -> None:
        self.pending.append(self.types.Part(text=text))
        self.size += estimate_tokens(text)

    def estimate(self) -> int:
        return self.size

    def abort(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


# ====================================================================== provider objects


def make_client(provider: str, key: str, timeout: float = REQUEST_TIMEOUT):
    if provider == "anthropic":
        import anthropic

        return anthropic.Anthropic(api_key=key, base_url=ORIGINS["anthropic"], max_retries=0, timeout=timeout)
    if provider == "openai":
        import openai

        return openai.OpenAI(api_key=key, base_url=ORIGINS["openai"], max_retries=0, timeout=timeout,
                             organization=None, project=None)
    if provider == "gemini":
        from google import genai
        from google.genai import types

        return genai.Client(api_key=key, vertexai=False,
                            http_options=types.HttpOptions(base_url=ORIGINS["gemini"], timeout=int(timeout * 1000)))
    raise ValueError("unknown hosted provider")


_SESSIONS = {"anthropic": AnthropicSession, "openai": OpenAISession, "gemini": GeminiSession}


class HostedProvider:
    """One per turn: the selected provider and model, with the key opened for this turn."""

    def __init__(self, name: str, model: str, key: str, context: int, output: int, client_factory=make_client) -> None:
        self.name = name
        self.model = model
        self.__key = key
        self.context = context
        self.output = output
        self.client_factory = client_factory

    def open(self, system: str, user: str, tools: List[Dict], limits: Limits, cancelled) -> object:
        client = self.client_factory(self.name, self.__key)
        return _SESSIONS[self.name](client, self.model, system, user, tools, limits, cancelled)

    def context_tokens(self) -> int:
        return self.context

    def count(self, text: str) -> int:
        return estimate_tokens(text)

    def __repr__(self) -> str:
        return f"HostedProvider({self.name}, {self.model})"


def list_models(provider: str, key: str, client_factory=make_client) -> List[ModelInfo]:
    """Free metadata endpoints only; no generation, so no usage is billed."""
    client = client_factory(provider, key, 30.0)
    try:
        if provider == "anthropic":
            page = client.models.list(limit=100)
            return [ModelInfo(m.id, m.display_name or m.id, getattr(m, "max_input_tokens", 0) or 0,
                              getattr(m, "max_tokens", 0) or 0) for m in page.data]
        if provider == "openai":
            found = []
            for m in client.models.list().data:
                ident = m.id
                if not ident.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-")) or any(s in ident for s in _OPENAI_SKIP):
                    continue
                found.append(ModelInfo(ident, ident))
            return sorted(found, key=lambda m: m.model_id)
        found = []
        for m in client.models.list():
            if "generateContent" not in (m.supported_actions or []):
                continue
            ident = (m.name or "").removeprefix("models/")
            if not ident.startswith("gemini") or any(s in ident for s in _GEMINI_SKIP):
                continue
            found.append(ModelInfo(ident, m.display_name or ident, m.input_token_limit or 0, m.output_token_limit or 0))
        return found
    except ProviderFailure:
        raise
    except Exception as error:
        raise classify(provider, error) from None
    finally:
        try:
            close = getattr(client, "close", None)
            if callable(close):
                close()
        except Exception:
            pass


def describe_model(provider: str, key: str, model: str, client_factory=make_client) -> ModelInfo:
    """Confirms the key can see the model, using the free retrieve endpoint."""
    client = client_factory(provider, key, 30.0)
    try:
        if provider == "anthropic":
            m = client.models.retrieve(model)
            return ModelInfo(m.id, m.display_name or m.id, getattr(m, "max_input_tokens", 0) or 0,
                             getattr(m, "max_tokens", 0) or 0)
        if provider == "openai":
            m = client.models.retrieve(model)
            return ModelInfo(m.id, m.id)
        m = client.models.get(model=model)
        return ModelInfo((m.name or model).removeprefix("models/"), m.display_name or model,
                         m.input_token_limit or 0, m.output_token_limit or 0)
    except Exception as error:
        raise classify(provider, error) from None
    finally:
        try:
            close = getattr(client, "close", None)
            if callable(close):
                close()
        except Exception:
            pass
