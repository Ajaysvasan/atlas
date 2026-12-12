"""The secrets file both services read, and the script that writes it."""

import base64
import os
import stat
import sys

import pytest

from grpc_server.settings import GrpcSettings
from portability import secrets_file
from scripts import make_secrets


def test_the_default_lives_under_the_home_directory(monkeypatch):
    monkeypatch.delenv("ATLAS_SECRETS_FILE")
    assert secrets_file.secrets_path().parts[-3:] == (".config", "atlas", "secrets.env")


def test_tests_never_read_the_real_file():
    assert not secrets_file.secrets_path().exists()


def test_plain_and_exported_lines_are_both_read(tmp_path):
    path = tmp_path / "s.env"
    path.write_text('# comment\nexport A="one"\nB=two=2\nC=\'three\'\n\nnot a line\n')
    assert secrets_file.read_env_file(path) == {"A": "one", "B": "two=2", "C": "three"}


def test_the_grpc_settings_read_the_token_from_the_file(tmp_path, monkeypatch):
    path = tmp_path / "s.env"
    path.write_text("ATLAS_GRPC_SERVICE_TOKEN=" + "t" * 32 + "\n")
    monkeypatch.setenv("ATLAS_SECRETS_FILE", str(path))
    monkeypatch.delenv("ATLAS_GRPC_SERVICE_TOKEN", raising=False)
    with pytest.MonkeyPatch.context() as scoped:
        scoped.setattr("dotenv.load_dotenv", lambda *a, **k: False)
        assert GrpcSettings.from_environment().service_token == "t" * 32
    os.environ.pop("ATLAS_GRPC_SERVICE_TOKEN", None)


def test_the_environment_wins_over_the_file(tmp_path, monkeypatch):
    path = tmp_path / "s.env"
    path.write_text("ATLAS_X_TEST=file\n")
    monkeypatch.setenv("ATLAS_SECRETS_FILE", str(path))
    monkeypatch.setenv("ATLAS_X_TEST", "environment")
    secrets_file.load_secrets()
    assert os.environ["ATLAS_X_TEST"] == "environment"


class TestMakeSecrets:
    def test_creates_both_usable_values_privately(self, tmp_path, capsys):
        path = tmp_path / "atlas" / "secrets.env"
        assert make_secrets.main(["--path", str(path)]) == 0
        values = secrets_file.read_env_file(path)
        assert len(base64.b64decode(values[make_secrets.JWT])) == 48
        assert len(values[make_secrets.TOKEN]) == 64
        out = capsys.readouterr().out
        assert values[make_secrets.JWT] not in out and values[make_secrets.TOKEN] not in out
        if sys.platform != "win32":
            assert stat.S_IMODE(path.stat().st_mode) == 0o600

    def test_keeps_what_is_there_and_drops_export(self, tmp_path):
        path = tmp_path / "secrets.env"
        jwt = base64.b64encode(b"k" * 40).decode()
        path.write_text(f'export {make_secrets.JWT}="{jwt}"\nexport {make_secrets.TOKEN}="{"a" * 64}"\nOTHER=x\n')
        make_secrets.main(["--path", str(path)])
        text = path.read_text()
        assert "export" not in text and f"{make_secrets.JWT}={jwt}\n" in text and "OTHER=x" in text

    def test_replaces_unusable_values_and_rotates_on_request(self, tmp_path):
        path = tmp_path / "secrets.env"
        path.write_text(f"{make_secrets.JWT}=short\n{make_secrets.TOKEN}=tiny\n")
        make_secrets.main(["--path", str(path)])
        first = secrets_file.read_env_file(path)
        assert make_secrets.jwt_usable(first[make_secrets.JWT]) and make_secrets.token_usable(first[make_secrets.TOKEN])
        make_secrets.main(["--path", str(path), "--rotate"])
        assert secrets_file.read_env_file(path)[make_secrets.TOKEN] != first[make_secrets.TOKEN]
