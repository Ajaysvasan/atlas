"""The local model manifest, verified resumable downloads (against a fake HTTP server) and the runtime."""

import hashlib
import importlib.machinery
import inspect
import json
import os
import time
from dataclasses import replace

import httpx
import pytest

from coding_layer import downloads as downloads_module
from coding_layer.downloads import DownloadManager, allowed_url
from coding_layer.errors import Cancelled, CodingError, Invalid, ModelUnavailable, NotFound
from coding_layer.local_models import load_manifest
from coding_layer.providers.base import Limits
from coding_layer.providers.local import LocalProvider, LocalRuntime

from .conftest import ALICE, BOB

PAYLOAD = os.urandom(300_000)


def test_manifest_pins_the_reviewed_model():
    manifest = load_manifest()
    model = manifest["qwen2.5-coder-3b-instruct-q4_k_m"]
    assert model.size == 2_104_932_800 and len(model.sha256) == 64
    assert model.revision in model.url and model.url.startswith("https://huggingface.co/")
    assert "non-commercial" in model.license and model.context_tokens == 16384


def test_allowed_download_hosts():
    assert allowed_url("https://huggingface.co/x") and allowed_url("https://us.aws.cdn.hf.co/x")
    assert allowed_url("https://cdn-lfs.huggingface.co/x")
    for bad in ("http://huggingface.co/x", "https://huggingface.co.evil.com/x", "https://evil.com/huggingface.co",
                "https://hf.co.evil.net/x"):
        assert not allowed_url(bad), bad


class FakeServer:
    """Serves PAYLOAD behind one redirect, honouring Range; records requests."""

    def __init__(self, payload=PAYLOAD, redirect_to="https://us.aws.cdn.hf.co/file", ignore_range=False):
        self.payload = payload
        self.redirect_to = redirect_to
        self.ignore_range = ignore_range
        self.requests = []
        self.stall = False

    def handler(self, request):
        self.requests.append((str(request.url), request.headers.get("range")))
        if request.url.host == "huggingface.co":
            return httpx.Response(302, headers={"location": self.redirect_to})
        data = self.payload
        start = 0
        header = request.headers.get("range")
        if header and not self.ignore_range:
            start = int(header.split("=")[1].rstrip("-"))
            return httpx.Response(206, headers={"content-length": str(len(data) - start)}, content=data[start:])
        return httpx.Response(200, headers={"content-length": str(len(data))}, content=data)

    def factory(self):
        return httpx.Client(transport=httpx.MockTransport(self.handler), follow_redirects=False)


@pytest.fixture
def small_manifest():
    model = load_manifest()["qwen2.5-coder-3b-instruct-q4_k_m"]
    return {model.key: replace(model, size=len(PAYLOAD), sha256=hashlib.sha256(PAYLOAD).hexdigest())}


def make(store, settings, manifest, server):
    return DownloadManager(store, settings, manifest, http_factory=server.factory)


def finish(manager, user, download_id, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        row = manager.status(user, download_id)
        if row["state"] not in ("queued", "downloading", "verifying"):
            return row
        time.sleep(0.02)
    raise AssertionError("download did not finish")


def test_download_verifies_and_installs(store, settings, small_manifest):
    server = FakeServer()
    manager = make(store, settings, small_manifest, server)
    key = next(iter(small_manifest))
    row = manager.start(ALICE, key, "dl-request-1")
    done = finish(manager, ALICE, row["download_id"])
    assert done["state"] == "installed" and done["bytes_done"] == len(PAYLOAD)
    model = small_manifest[key]
    assert manager.installed(model) and manager.final_path(model).read_bytes() == PAYLOAD
    assert not (settings.models_dir / f"{model.file}.part").exists()
    assert manager.start(ALICE, key, "dl-request-1")["download_id"] == row["download_id"]    # idempotent
    with pytest.raises(NotFound):
        manager.status(BOB, row["download_id"])


def test_resume_uses_a_range_request(store, settings, small_manifest):
    server = FakeServer()
    manager = make(store, settings, small_manifest, server)
    model = next(iter(small_manifest.values()))
    settings.models_dir.mkdir(parents=True)
    (settings.models_dir / f"{model.file}.part").write_bytes(PAYLOAD[:100_000])
    done = finish(manager, ALICE, manager.start(ALICE, model.key)["download_id"])
    assert done["state"] == "installed" and done["resumed"]
    assert ("https://us.aws.cdn.hf.co/file", "bytes=100000-") in server.requests


def test_checksum_mismatch_deletes_the_file(store, settings, small_manifest):
    server = FakeServer(payload=b"x" * len(PAYLOAD))
    manager = make(store, settings, small_manifest, server)
    model = next(iter(small_manifest.values()))
    done = finish(manager, ALICE, manager.start(ALICE, model.key)["download_id"])
    assert done["state"] == "failed" and done["error_code"] == "CHECKSUM_MISMATCH"
    assert not manager.installed(model) and not (settings.models_dir / f"{model.file}.part").exists()


def test_untrusted_redirect_is_refused(store, settings, small_manifest):
    manager = make(store, settings, small_manifest, FakeServer(redirect_to="https://evil.example/file"))
    done = finish(manager, ALICE, manager.start(ALICE, next(iter(small_manifest)))["download_id"])
    assert done["state"] == "failed" and done["error_code"] == "DOWNLOAD_ORIGIN"


def test_insufficient_disk_space(store, settings, small_manifest, monkeypatch):
    monkeypatch.setattr(downloads_module.shutil, "disk_usage", lambda p: type("U", (), {"free": 10})())
    manager = make(store, settings, small_manifest, FakeServer())
    done = finish(manager, ALICE, manager.start(ALICE, next(iter(small_manifest)))["download_id"])
    assert done["state"] == "failed" and done["error_code"] == "INSUFFICIENT_STORAGE"


def test_cancel_keeps_the_part_and_retry_resumes(store, settings, small_manifest, monkeypatch):
    monkeypatch.setattr(downloads_module, "CHUNK", 1024)
    server = FakeServer()
    gate = {"count": 0}
    original = server.handler

    def slow(request):
        response = original(request)
        if request.url.host != "huggingface.co":
            def chunks():
                for i in range(0, len(response.content), 1024):
                    gate["count"] += 1
                    time.sleep(0.002)
                    yield response.content[i:i + 1024]
            return httpx.Response(response.status_code, headers=response.headers, content=chunks())
        return response

    server.handler = slow
    manager = make(store, settings, small_manifest, server)
    model = next(iter(small_manifest.values()))
    row = manager.start(ALICE, model.key)
    while gate["count"] < 5:
        time.sleep(0.005)
    cancelled = manager.cancel(ALICE, row["download_id"])
    assert cancelled["state"] == "cancelled"
    manager.wait(model.key, 5)
    assert (settings.models_dir / f"{model.file}.part").exists()
    server.handler = original
    manager.retry(ALICE, row["download_id"])
    assert finish(manager, ALICE, row["download_id"])["state"] == "installed"


def test_existing_file_is_verified_not_downloaded(store, settings, small_manifest):
    server = FakeServer()
    manager = make(store, settings, small_manifest, server)
    model = next(iter(small_manifest.values()))
    settings.models_dir.mkdir(parents=True)
    manager.final_path(model).write_bytes(PAYLOAD)
    assert finish(manager, ALICE, manager.start(ALICE, model.key)["download_id"])["state"] == "installed"
    assert server.requests == []


def test_unknown_model_and_restart_recovery(store, settings, small_manifest):
    manager = make(store, settings, small_manifest, FakeServer())
    with pytest.raises(Invalid):
        manager.start(ALICE, "some-other-model")
    store.execute("INSERT INTO coding_downloads (download_id, user_id, model_key, state, started_at) "
                  "VALUES ('d1', ?, 'k', 'downloading', 'x')", (ALICE,))
    assert manager.recover() == 1
    assert store.one("SELECT state, error_code FROM coding_downloads WHERE download_id = 'd1'") == \
        {"state": "failed", "error_code": "DOWNLOAD_INTERRUPTED"}


# ---------------------------------------------------------------- runtime


def _real_chat_parameters():
    """The keyword arguments the installed llama-cpp-python accepts, or None where it is not installed."""
    if importlib.machinery.PathFinder.find_spec("llama_cpp") is None:
        return None
    from llama_cpp import Llama

    return set(inspect.signature(Llama.create_chat_completion).parameters) - {"self"}


REAL_CHAT_PARAMETERS = _real_chat_parameters()


class FakeLlama:
    """Answers like llama-cpp-python, streamed in small pieces, and refuses an argument the real one would."""

    def __init__(self, replies, on_piece=None):
        self.replies = list(replies)
        self.requests = []
        self.closed = False
        self.stream_closed = False
        self.on_piece = on_piece

    def create_chat_completion(self, **request):
        if REAL_CHAT_PARAMETERS is not None:
            unknown = set(request) - REAL_CHAT_PARAMETERS
            assert not unknown, f"llama-cpp-python's create_chat_completion has no {sorted(unknown)}"
        self.requests.append(request)
        text = self.replies.pop(0) if request.get("max_tokens", 0) > 4 else "ok"
        if not request.get("stream"):
            return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 30}}
        return self._stream(text)

    def _stream(self, text):
        try:
            yield {"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]}
            for start in range(0, len(text), 4):
                if self.on_piece:
                    self.on_piece()
                yield {"choices": [{"delta": {"content": text[start:start + 4]}, "finish_reason": None}]}
            yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        finally:
            self.stream_closed = True

    def close(self):
        self.closed = True


@pytest.fixture
def installed(store, settings, small_manifest):
    manager = make(store, settings, small_manifest, FakeServer())
    model = next(iter(small_manifest.values()))
    settings.models_dir.mkdir(parents=True)
    manager.final_path(model).write_bytes(PAYLOAD)
    assert manager.verify_existing(model)
    return manager, model


def test_runtime_refuses_missing_model_and_low_memory(store, settings, small_manifest, installed):
    manager, model = installed
    runtime = LocalRuntime(manager, 600, loader=lambda *a: FakeLlama([]), ram=lambda: 1.0)
    with pytest.raises(ModelUnavailable, match="memory"):
        with runtime.acquire(model):
            pass
    other = make(store, settings, {"x": replace(model, key="x", file="other.gguf")}, FakeServer())
    with pytest.raises(ModelUnavailable, match="not downloaded"):
        with LocalRuntime(other, 600, loader=lambda *a: FakeLlama([]), ram=lambda: 64.0).acquire(
                replace(model, key="x", file="other.gguf")):
            pass


def test_local_session_uses_the_json_grammar_and_releases_when_idle(installed):
    manager, model = installed
    llama = FakeLlama(['{"kind":"tool","tool":"read_file","arguments":{"path":"a.py"}}'])
    runtime = LocalRuntime(manager, 1, loader=lambda *a: llama, ram=lambda: 64.0)
    session = LocalProvider(runtime, model).open("system", "user", [], Limits(16384, 512, time.monotonic() + 60),
                                                 lambda: False)
    step = session.send()
    assert step.actions[0].name == "read_file" and step.actions[0].call_id == "local_1"
    request = llama.requests[-1]
    assert request["response_format"]["type"] == "json_object" and "kind" in request["response_format"]["schema"]["properties"]
    assert request["stream"] is True and llama.stream_closed
    assert step.output_tokens > 0 and session.estimate() > step.input_tokens
    assert runtime.status(model)["state"] == "ready"
    time.sleep(1.5)
    assert llama.closed and runtime.status(model)["state"] == "downloaded"


def test_cancellation_and_the_deadline_stop_generation_between_tokens(installed):
    manager, model = installed
    reply = '{"kind":"final","segments":[{"type":"prose","text":"a long answer that is still streaming"}]}'
    stop = []
    llama = FakeLlama([reply, reply], on_piece=lambda: len(llama.requests) and stop.append(1))
    runtime = LocalRuntime(manager, 600, loader=lambda *a: llama, ram=lambda: 64.0)
    session = LocalProvider(runtime, model).open("system", "user", [], Limits(16384, 512, time.monotonic() + 60),
                                                 lambda: len(stop) > 3)
    with pytest.raises(Cancelled):
        session.send()
    assert llama.stream_closed and len(stop) < len(reply) // 4

    llama.stream_closed = False
    late = LocalProvider(runtime, model).open("system", "user", [], Limits(16384, 512, time.monotonic() - 1),
                                              lambda: False)
    with pytest.raises(CodingError) as caught:
        late.send()
    assert caught.value.code == "TURN_TIMEOUT" and llama.stream_closed


def test_load_failure_is_reported_safely(installed):
    manager, model = installed

    def broken(*args):
        raise RuntimeError("/home/someone/models/x.gguf: invalid magic")

    runtime = LocalRuntime(manager, 600, loader=broken, ram=lambda: 64.0)
    with pytest.raises(ModelUnavailable) as caught:
        with runtime.acquire(model):
            pass
    assert "/home" not in caught.value.message and runtime.status(model)["state"] == "failed"
