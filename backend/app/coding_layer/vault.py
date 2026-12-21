"""Provider API keys: sealed with AES-GCM under a wrapping key kept apart from the database, or held in memory only.

The wrapping key lives in its own 0600 file (default ~/.config/atlas/coding.key,
ATLAS_CODING_KEY_FILE), never in coding.db, so a copy of the database alone
reveals nothing. When that file cannot be created or read safely, persistent
saving is refused and only session-only keys (in memory, with an expiry) are
offered: there is no plaintext fallback. A key is never returned to a caller,
logged, or put in an exception message; `Secret` hides it from repr and str.
"""

import os
import secrets as random  # the standard library module
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

from config import get_logger

logger = get_logger(__name__)

KEY_BYTES = 32
NONCE_BYTES = 12
_FORMAT = b"acv1"


class Secret:
    """A string that will not print itself."""

    __slots__ = ("__value",)

    def __init__(self, value: str) -> None:
        self.__value = value

    def reveal(self) -> str:
        return self.__value

    def __repr__(self) -> str:
        return "Secret(****)"

    __str__ = __repr__


@dataclass(frozen=True)
class SessionKey:
    secret: Secret
    expires_at: float
    reference: str

    @property
    def expires_iso(self) -> str:
        from datetime import datetime, timezone

        return datetime.fromtimestamp(self.expires_at, timezone.utc).isoformat()


class WrappingKeyUnavailable(Exception):
    pass


class Vault:
    """Seals and opens provider keys; also holds session-only keys per (user, provider)."""

    def __init__(self, key_file: Path, session_seconds: int) -> None:
        self.key_file = Path(key_file)
        self.session_seconds = session_seconds
        self.__key: bytes | None = None
        self.__problem: str | None = None
        self.__sessions: Dict[Tuple[str, str], SessionKey] = {}
        self.__lock = threading.Lock()
        try:
            self.__key = self.__load_or_create()
        except WrappingKeyUnavailable as error:
            self.__problem = str(error)
            logger.warning("Saved coding keys are disabled: %s", error)

    @property
    def secure(self) -> bool:
        return self.__key is not None

    @property
    def description(self) -> str:
        if self.secure:
            return ("Saved keys are encrypted (AES-256-GCM) with a key kept in a separate owner-only file "
                    "on the machine running Atlas, not in its database.")
        return ("Keys cannot be saved securely on this machine, so they are kept in memory only for this "
                "session and forgotten when Atlas restarts or the session expires.")

    def __load_or_create(self) -> bytes:
        path = self.key_file
        try:
            if path.exists():
                if os.name != "nt" and (path.stat().st_mode & 0o077):
                    raise WrappingKeyUnavailable("the key file is readable by other users")
                data = path.read_bytes()
                if len(data) != KEY_BYTES:
                    raise WrappingKeyUnavailable("the key file is damaged")
                return data
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                path.parent.chmod(0o700)
            except OSError:
                pass
            key = random.token_bytes(KEY_BYTES)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
            descriptor = os.open(path, flags, 0o600)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(key)
                handle.flush()
                os.fsync(handle.fileno())
            return key
        except WrappingKeyUnavailable:
            raise
        except OSError as error:
            raise WrappingKeyUnavailable(f"the key file could not be used ({error.__class__.__name__})") from None

    def seal(self, plaintext: Secret, associated: str) -> bytes:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if self.__key is None:
            raise WrappingKeyUnavailable(self.__problem or "no wrapping key")
        nonce = random.token_bytes(NONCE_BYTES)
        sealed = AESGCM(self.__key).encrypt(nonce, plaintext.reveal().encode("utf-8"), associated.encode())
        return _FORMAT + nonce + sealed

    def open(self, blob: bytes, associated: str) -> Secret:
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if self.__key is None:
            raise WrappingKeyUnavailable(self.__problem or "no wrapping key")
        if not blob.startswith(_FORMAT):
            raise WrappingKeyUnavailable("unknown sealed format")
        nonce, body = blob[len(_FORMAT):len(_FORMAT) + NONCE_BYTES], blob[len(_FORMAT) + NONCE_BYTES:]
        try:
            return Secret(AESGCM(self.__key).decrypt(nonce, body, associated.encode()).decode("utf-8"))
        except InvalidTag:
            raise WrappingKeyUnavailable("a saved key could not be opened (wrong wrapping key)") from None

    # ------------------------------------------------------------ session-only

    def put_session(self, user_id: str, provider: str, secret: Secret, reference: str) -> SessionKey:
        entry = SessionKey(secret, time.time() + self.session_seconds, reference)
        with self.__lock:
            self.__sessions[(user_id, provider)] = entry
        return entry

    def session(self, user_id: str, provider: str) -> SessionKey | None:
        with self.__lock:
            entry = self.__sessions.get((user_id, provider))
            if entry is not None and entry.expires_at <= time.time():
                del self.__sessions[(user_id, provider)]
                return None
            return entry

    def drop_session(self, user_id: str, provider: str) -> bool:
        with self.__lock:
            return self.__sessions.pop((user_id, provider), None) is not None
