"""Anthropic, OpenAI and Gemini adapters against fake SDK clients: no network, no real keys, no usage."""

import json
import time
from types import SimpleNamespace

import httpx
import pytest

from coding_layer import actions as A
from coding_layer.errors import ProviderFailure
from coding_layer.providers import hosted
from coding_layer.providers.base import Limits, Outcome

from .conftest import FAKE_KEY

LIMITS = Limits(32000, 1024, time.monotonic() + 600)


def anthropic_reply(content, stop="tool_use", model="claude-opus-5-5"):
    return SimpleNamespace(content=content, stop_reason=stop, model=model,
                           usage=SimpleNamespace(input_tokens=100, output_tokens=20))


def test_anthropic_tool_loop_keeps_raw_content_and_uses_fallback_beta(fake_clients):
    thinking = SimpleNamespace(type="thinking", thinking="", signature="sig")
    use = SimpleNamespace(type="tool_use", id="tu_1", name="read_file", input={"path": "a.py"})
    fake_clients.responses = [anthropic_reply([thinking, use]),
                              anthropic_reply([SimpleNamespace(type="text", text="Done.")], stop="end_turn")]
    provider = hosted.HostedProvider("anthropic", "claude-opus-5-5", FAKE_KEY, 100000, 1024, fake_clients.factory)
    session = provider.open("system", "user", A.ALL_TOOLS, LIMITS, lambda: False)
    step = session.send()
    assert isinstance(step.actions[0], A.ToolCall) and step.actions[0].call_id == "tu_1"
    _, request = fake_clients.requests[0]
    assert request["betas"] == [hosted.FALLBACK_BETA] and request["fallbacks"] == "default"
    assert "temperature" not in request and request["tools"][0]["input_schema"]["type"] == "object"
    session.add_outcomes([Outcome("tu_1", "read_file", "file text")])
    final = session.send()
    assert isinstance(final.actions[0], A.Final) and final.actions[0].prose == "Done."
    messages = fake_clients.requests[1][1]["messages"]
    assert messages[1]["content"][0] is thinking                     # passed back unchanged within the turn
    assert messages[2]["content"][0] == {"type": "tool_result", "tool_use_id": "tu_1", "content": "file text",
                                         "is_error": False}
    assert fake_clients.keys == [FAKE_KEY] and FAKE_KEY not in repr(provider)


def test_anthropic_without_fallback_model_uses_plain_messages(fake_clients):
    fake_clients.responses = [anthropic_reply([SimpleNamespace(type="text", text="hi")], stop="end_turn",
                                              model="claude-haiku-5-5")]
    provider = hosted.HostedProvider("anthropic", "claude-haiku-5-5", FAKE_KEY, 100000, 1024, fake_clients.factory)
    provider.open("s", "u", A.ALL_TOOLS, LIMITS, lambda: False).send()
    assert "betas" not in fake_clients.requests[0][1]


def test_anthropic_cut_off_and_refusal(fake_clients):
    use = SimpleNamespace(type="tool_use", id="tu_9", name="read_file", input={})
    fake_clients.responses = [anthropic_reply([use], stop="max_tokens"), anthropic_reply([], stop="refusal")]
    session = hosted.HostedProvider("anthropic", "claude-opus-5-5", FAKE_KEY, 1, 1, fake_clients.factory).open(
        "s", "u", A.ALL_TOOLS, LIMITS, lambda: False)
    step = session.send()
    assert step.cut_off and isinstance(step.actions[0], A.Malformed) and step.actions[0].call_id == "tu_9"
    assert session.send().refused


def test_openai_tool_loop(fake_clients):
    call = SimpleNamespace(id="call_1", function=SimpleNamespace(name="propose_changes", arguments=json.dumps(
        {"summary": "fix", "edits": [{"operation": "create", "path": "a.py", "content": "x"}]})))
    message = SimpleNamespace(content=None, tool_calls=[call], refusal=None)
    fake_clients.responses = [SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
                                              usage=SimpleNamespace(prompt_tokens=50, completion_tokens=10), model="gpt-5")]
    session = hosted.HostedProvider("openai", "gpt-5", FAKE_KEY, 100000, 1024, fake_clients.factory).open(
        "sys", "user", A.ALL_TOOLS, LIMITS, lambda: False)
    step = session.send()
    assert isinstance(step.actions[0], A.Proposal)
    request = fake_clients.requests[0][1]
    assert request["messages"][0] == {"role": "system", "content": "sys"}
    assert request["max_completion_tokens"] == 1024 and request["tools"][0]["type"] == "function"
    session.add_outcomes([Outcome("call_1", "propose_changes", "rejected", True)])
    assert session.messages[-1] == {"role": "tool", "tool_call_id": "call_1", "content": "ERROR: rejected"}


def test_gemini_keeps_thought_signatures(fake_clients):
    from google.genai import types

    part = types.Part(function_call=types.FunctionCall(name="read_file", args={"path": "a.py"}, id="fc1"),
                      thought_signature=b"signature")
    content = types.Content(role="model", parts=[part])
    fake_clients.responses = [SimpleNamespace(
        candidates=[SimpleNamespace(content=content, finish_reason=types.FinishReason.STOP)],
        usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=2),
        model_version="gemini-2.5-pro", prompt_feedback=None)]
    session = hosted.HostedProvider("gemini", "gemini-2.5-pro", FAKE_KEY, 100000, 1024, fake_clients.factory).open(
        "sys", "user", A.ALL_TOOLS, LIMITS, lambda: False)
    step = session.send()
    assert isinstance(step.actions[0], A.ToolCall) and step.output_tokens == 7
    assert session.contents[-1] is content
    config = fake_clients.requests[0][1]["config"]
    assert config.automatic_function_calling.disable is True and config.system_instruction == "sys"
    session.add_outcomes([Outcome("fc1", "read_file", "text")])
    assert session.pending[0].function_response.response == {"output": "text"}


def _status_error(cls, status, body=None, headers=None):
    request = httpx.Request("POST", "https://api.example/v1")
    response = httpx.Response(status, request=request, headers=headers or {}, json=body or {})
    return cls("error text that must not be shown", response=response, body=body)


@pytest.mark.parametrize("module_name", ["anthropic", "openai"])
def test_sdk_errors_become_categories(module_name):
    module = __import__(module_name)
    assert hosted.classify(module_name, _status_error(module.AuthenticationError, 401)).category == "auth"
    assert hosted.classify(module_name, _status_error(module.PermissionDeniedError, 403)).category == "entitlement"
    assert hosted.classify(module_name, _status_error(module.NotFoundError, 404)).category == "model"
    limited = hosted.classify(module_name, _status_error(module.RateLimitError, 429, headers={"retry-after": "12"}))
    assert limited.category == "rate_limit" and limited.retry_after == 12
    assert hosted.classify(module_name, module.APITimeoutError(request=httpx.Request("GET", "https://x"))).category == "timeout"
    assert hosted.classify(module_name, module.APIConnectionError(request=httpx.Request("GET", "https://x"))).category == "network"
    big = _status_error(module.BadRequestError, 400, body={"error": {"message": "prompt is too long: 300000 tokens"}})
    assert hosted.classify(module_name, big).category == "context"
    failure = hosted.classify(module_name, _status_error(module.InternalServerError, 500))
    assert failure.category == "provider" and "must not be shown" not in failure.message


def test_openai_insufficient_quota_is_entitlement():
    import openai

    error = _status_error(openai.RateLimitError, 429, body={"error": {"code": "insufficient_quota"}})
    assert hosted.classify("openai", error).category == "entitlement"


def test_gemini_errors():
    from google.genai import errors

    assert hosted.classify("gemini", errors.ClientError(400, {"error": {"message": "API key not valid",
                                                                         "status": "INVALID_ARGUMENT"}})).category == "auth"
    assert hosted.classify("gemini", errors.ClientError(429, {"error": {"message": "quota"}})).category == "rate_limit"
    busy = hosted.classify("gemini", errors.ServerError(503, {"error": {"message": "high demand", "status": "UNAVAILABLE"}}))
    assert busy.category == "overloaded" and busy.code == "PROVIDER_OVERLOADED" and busy.retry_after == 30
    late = hosted.classify("gemini", errors.ServerError(504, {"error": {"message": "x", "status": "DEADLINE_EXCEEDED"}}))
    assert late.category == "timeout"
    assert hosted.classify("gemini", errors.ServerError(500, {"error": {"message": "down"}})).category == "provider"
    retired = hosted.classify("gemini", errors.ClientError(404, {"error": {"message": "no longer available", "status": "NOT_FOUND"}}))
    assert retired.category == "model" and "Choose another model" in retired.message


def test_anthropic_overloaded_is_its_own_category():
    import anthropic

    failure = hosted.classify("anthropic", _status_error(anthropic.InternalServerError, 529))
    assert failure.category == "overloaded" and failure.retry_after == 30


def test_gemini_listing_leaves_out_image_models(fake_clients):
    def model(name, display):
        return SimpleNamespace(name=f"models/{name}", display_name=display, supported_actions=["generateContent"],
                               input_token_limit=1_048_576, output_token_limit=65_536)

    fake_clients.models = [model("gemini-3.8-flash", "Gemini 3.8 Flash"), model("gemini-3.1-flash-image", "Nano Banana 2"),
                           model("gemini-nano-banana-3", "Nano Banana 3"),
                           SimpleNamespace(name="models/text-embedding-004", display_name="Embedding",
                                           supported_actions=["embedContent"], input_token_limit=0, output_token_limit=0)]
    found = hosted.list_models("gemini", FAKE_KEY, fake_clients.factory)
    assert [m.model_id for m in found] == ["gemini-3.8-flash"] and hosted.DEFAULT_MODELS["gemini"] == "gemini-3.8-flash"


def test_clients_always_use_the_approved_origins(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://evil.example")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://evil.example/v1")
    anthropic_client = hosted.make_client("anthropic", FAKE_KEY)
    openai_client = hosted.make_client("openai", FAKE_KEY)
    assert str(anthropic_client.base_url).startswith("https://api.anthropic.com")
    assert str(openai_client.base_url).startswith("https://api.openai.com/v1")
    assert anthropic_client.max_retries == 0 and openai_client.max_retries == 0
    gemini_client = hosted.make_client("gemini", FAKE_KEY)
    assert gemini_client._api_client._http_options.base_url.startswith("https://generativelanguage.googleapis.com")


def test_listing_models_uses_metadata_endpoints(fake_clients):
    fake_clients.models = [SimpleNamespace(id="claude-opus-5-5", display_name="Claude Opus 5.5",
                                           max_input_tokens=1_000_000, max_tokens=128_000)]
    found = hosted.list_models("anthropic", FAKE_KEY, fake_clients.factory)
    assert found[0].context_tokens == 1_000_000 and fake_clients.requests == [] and fake_clients.closed == 1
    fake_clients.models = [SimpleNamespace(id=i) for i in ("gpt-5", "whisper-1", "text-embedding-3", "o4-mini")]
    assert [m.model_id for m in hosted.list_models("openai", FAKE_KEY, fake_clients.factory)] == ["gpt-5", "o4-mini"]


def test_describe_model_maps_failures(fake_clients):
    import anthropic

    fake_clients.raise_error = _status_error(anthropic.AuthenticationError, 401)
    with pytest.raises(ProviderFailure) as caught:
        hosted.describe_model("anthropic", FAKE_KEY, "claude-opus-5-5", fake_clients.factory)
    assert caught.value.code == "PROVIDER_AUTH"
