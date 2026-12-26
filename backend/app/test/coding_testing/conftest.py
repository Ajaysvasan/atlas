"""Fixtures for the coding layer: a private settings tree, a project folder of fakes, and service helpers.

Nothing here touches the user's projects, ~/.config, a real model or a real
provider: the root conftest already points Config.CODING_DIR,
CODING_MODELS_DIR and ATLAS_CODING_KEY_FILE at per-test temporary paths.
"""

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from coding_layer.common import new_id
from coding_layer.service import ACTIVE_RUNS, CodingService
from coding_layer.settings import CodingSettings
from coding_layer.store import CodingStore
from coding_layer.workspaces import WorkspaceManager

ALICE = "6f1c2c0e-9a43-4b8e-8d2c-aaaaaaaaaaaa"
BOB = "6f1c2c0e-9a43-4b8e-8d2c-bbbbbbbbbbbb"
FAKE_KEY = "test-key-not-real-0123456789abcdef"


@pytest.fixture
def settings(tmp_path) -> CodingSettings:
    return CodingSettings(data_dir=tmp_path / "data", models_dir=tmp_path / "models",
                          key_file=tmp_path / "keys" / "coding.key", test_provider=True, local_idle_seconds=600)


@pytest.fixture
def store(settings):
    opened = CodingStore(settings.database)
    opened.migrate()
    yield opened
    opened.close()


@pytest.fixture
def manager(store, settings) -> WorkspaceManager:
    return WorkspaceManager(store, settings)


@pytest.fixture
def projects(tmp_path) -> Path:
    """A granted parent folder holding one small sample project (a throwaway copy, never a real project)."""
    folder = tmp_path / "projects"
    demo = folder / "demo"
    (demo / "src").mkdir(parents=True)
    (demo / "src" / "calc.py").write_text("def add(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a * b\n")
    (demo / "README.md").write_text("# Demo\n\nA sample project for tests.\n")
    (demo / ".env").write_text("SECRET=not-for-models\n")
    (demo / "node_modules" / "pkg").mkdir(parents=True)
    (demo / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1;\n")
    return folder


@pytest.fixture
def service(settings):
    created = CodingService(settings)
    yield created
    created.close()


def wait_run(service: CodingService, user: str, run_id: str, timeout: float = 15.0) -> dict:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        run = service.get_run(user, run_id)
        if run["status"] not in ACTIVE_RUNS:
            return run
        time.sleep(0.02)
    raise AssertionError(f"run {run_id} did not finish: {service.get_run(user, run_id)}")


def open_demo(service: CodingService, projects: Path, user: str = ALICE) -> dict:
    root = service.workspaces.grant_root(user, projects)
    return service.create_workspace(user, "existing", root["root_id"], "demo", "", "")


def client_id() -> str:
    return "req-" + new_id()


class FakeClients:
    """Stands in for the provider SDK clients; records every request and replays scripted responses."""

    def __init__(self) -> None:
        self.requests = []
        self.responses = []
        self.models = []
        self.raise_error = None
        self.closed = 0
        self.keys = []

    def factory(self, provider, key, timeout=300.0):
        self.keys.append(key)
        fake = self

        def create(**request):
            fake.requests.append((provider, request))
            if fake.raise_error is not None:
                raise fake.raise_error
            return fake.responses.pop(0)

        messages = SimpleNamespace(create=create)
        models = SimpleNamespace(
            list=lambda **kw: SimpleNamespace(data=fake.models) if provider != "gemini" else iter(fake.models),
            retrieve=lambda model: fake._retrieve(model), get=lambda model: fake._retrieve(model))
        return SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=messages),
                               chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
                               models=SimpleNamespace(**vars(models), generate_content=create)
                               if provider == "gemini" else models,
                               close=lambda: fake._close())

    def _retrieve(self, model):
        if self.raise_error is not None:
            raise self.raise_error
        for item in self.models:
            if getattr(item, "id", getattr(item, "name", "")).removeprefix("models/") == model:
                return item
        raise LookupError(model)

    def _close(self):
        self.closed += 1


@pytest.fixture
def fake_clients():
    return FakeClients()


def switch(service, user, provider, model_id):
    """set_active against the current version, as a fresh settings page would."""
    return service.set_active(user, provider, model_id, service.get_settings(user)["active"]["version"])
