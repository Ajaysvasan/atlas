"""The coding layer's limits and locations, from the environment; safe defaults, nothing secret."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from config import Config

MIB = 1024 * 1024


def _int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a whole number") from error
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _path(name: str, default) -> Path:
    configured = os.environ.get(name, "").strip()
    return Path(configured).expanduser() if configured else Path(default)


def default_key_file() -> Path:
    configured = os.environ.get("ATLAS_CODING_KEY_FILE", "").strip()
    return Path(configured).expanduser() if configured else Path.home() / ".config" / "atlas" / "coding.key"


@dataclass(frozen=True)
class CodingSettings:
    data_dir: Path
    models_dir: Path
    key_file: Path
    # Agent loop
    max_rounds: int = 10
    max_repairs: int = 2
    max_repeated_calls: int = 2
    turn_deadline_seconds: int = 900
    max_active_turns_per_session: int = 1
    workers: int = 2
    max_queued_turns: int = 8
    # Tools
    max_read_bytes: int = 96 * 1024
    max_tool_result_chars: int = 24_000
    max_search_results: int = 60
    max_list_entries: int = 400
    max_file_bytes: int = 2 * MIB          # larger files are never indexed or read whole
    tool_timeout_seconds: int = 10
    max_index_files: int = 20_000
    # Edits
    max_edit_files: int = 20
    max_new_file_bytes: int = 512 * 1024
    # Context
    hosted_context_cap: int = 60_000       # tokens sent to a hosted model, whatever it accepts
    hosted_output_cap: int = 8_192
    # Events and listings
    event_retention: int = 2_000           # events kept per run
    # Local model
    local_idle_seconds: int = 600
    session_key_seconds: int = 8 * 3600
    # Export
    max_export_bytes: int = 3 * MIB
    # Test provider: deterministic, offline. Never enabled unless asked for.
    test_provider: bool = False
    hosted_enabled: bool = True
    allowed_hosted: tuple = field(default=("anthropic", "openai", "gemini"))

    @property
    def database(self) -> Path:
        return self.data_dir / "coding.db"

    @property
    def users_dir(self) -> Path:
        return self.data_dir / "users"

    @classmethod
    def from_environment(cls) -> "CodingSettings":
        return cls(
            data_dir=_path("ATLAS_CODING_DIR", Config.CODING_DIR),
            models_dir=_path("ATLAS_CODING_MODELS_DIR", Config.CODING_MODELS_DIR),
            key_file=default_key_file(),
            max_rounds=_int("ATLAS_CODING_MAX_ROUNDS", 10, 1),
            turn_deadline_seconds=_int("ATLAS_CODING_TURN_DEADLINE", 900, 30),
            workers=_int("ATLAS_CODING_WORKERS", 2, 1),
            max_queued_turns=_int("ATLAS_CODING_MAX_QUEUED", 8, 0),
            hosted_context_cap=_int("ATLAS_CODING_HOSTED_CONTEXT", 60_000, 4_000),
            local_idle_seconds=_int("ATLAS_CODING_LOCAL_IDLE", 600, 30),
            test_provider=_flag("ATLAS_CODING_TEST_PROVIDER"),
            hosted_enabled=not _flag("ATLAS_CODING_DISABLE_HOSTED"),
        )
