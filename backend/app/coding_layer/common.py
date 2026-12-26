"""Identifiers and timestamps shared by the coding modules."""

import hashlib
import re
import uuid
from datetime import datetime, timezone

_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_CLIENT_ID = re.compile(r"^[A-Za-z0-9._:-]{8,80}$")
_USER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,127}$")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def new_id() -> str:
    return str(uuid.uuid4())


def is_id(value: str | None) -> bool:
    return bool(value) and bool(_UUID.match(value))


def is_client_id(value: str | None) -> bool:
    return bool(value) and bool(_CLIENT_ID.match(value))


def is_user(value: str | None) -> bool:
    return bool(value) and bool(_USER.match(value))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def user_dir_name(user_id: str) -> str:
    """A user's private directory name: a digest, so no user-chosen text reaches a path."""
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:32]
