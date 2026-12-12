"""The secrets both services share, in one file outside the repository, read directly by each."""

import os
from pathlib import Path
from typing import Dict

ENV_VARIABLE = "ATLAS_SECRETS_FILE"


def secrets_path() -> Path:
    """$ATLAS_SECRETS_FILE, else ~/.config/atlas/secrets.env (under %USERPROFILE% on Windows)."""
    configured = os.environ.get(ENV_VARIABLE)
    return Path(configured).expanduser() if configured else Path.home() / ".config" / "atlas" / "secrets.env"


def read_env_file(path: Path) -> Dict[str, str]:
    """KEY=value lines; also the older `export KEY="value"` form written for `source`."""
    values: Dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def load_secrets() -> None:
    """Put the file's values into the environment; a variable already set wins."""
    for key, value in read_env_file(secrets_path()).items():
        os.environ.setdefault(key, value)
