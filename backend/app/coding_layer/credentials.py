"""CL-07: per-user provider keys and the active model profile.

A key arrives only in an authenticated write, is checked for shape, and is
sealed with AES-256-GCM under a wrapping key kept outside the database (bound
to the user and provider as associated data). If the wrapping key is not
available the key is kept in memory for this process only, with an expiry,
and the user is told; there is no plaintext fallback. A saved key is never
returned: only whether one is configured, where it lives and when it was
last verified. Replacing or deleting a key changes its reference, which
revokes any turn still using the old one.
"""

import re
from typing import Dict, Tuple

from coding_layer.common import new_id, now
from coding_layer.errors import Invalid, SetupRequired, Stale
from coding_layer.providers.base import HOSTED, PROVIDERS
from coding_layer.store import CodingStore
from coding_layer.vault import Secret, Vault, WrappingKeyUnavailable
from config import get_logger

logger = get_logger(__name__)

MAX_KEY_CHARS = 512
_KEY_SHAPE = re.compile(r"^[A-Za-z0-9_\-.:+/=]{16,512}$")


def _associated(user_id: str, provider: str) -> str:
    return f"atlas-coding-credential:{user_id}:{provider}"


class CredentialService:
    def __init__(self, store: CodingStore, vault: Vault) -> None:
        self.store = store
        self.vault = vault

    def put(self, user_id: str, provider: str, key: Secret, persist: bool = True) -> Dict:
        if provider not in HOSTED:
            raise Invalid("Keys are only stored for Anthropic, OpenAI or Gemini.")
        value = key.reveal()
        if not value or len(value) > MAX_KEY_CHARS or not _KEY_SHAPE.match(value):
            raise Invalid("That does not look like an API key (unexpected length or characters).")
        reference = new_id()
        self.vault.drop_session(user_id, provider)
        if persist and self.vault.secure:
            try:
                sealed = self.vault.seal(key, _associated(user_id, provider))
            except WrappingKeyUnavailable:
                sealed = None
            if sealed is not None:
                with self.store.transaction():
                    self.store.execute("DELETE FROM coding_credentials WHERE user_id = ? AND provider = ?",
                                       (user_id, provider))
                    self.store.execute("INSERT INTO coding_credentials (credential_ref, user_id, provider, sealed, "
                                       "created_at) VALUES (?,?,?,?,?)", (reference, user_id, provider, sealed, now()))
                return self.status(user_id, provider)
        self.store.execute("DELETE FROM coding_credentials WHERE user_id = ? AND provider = ?", (user_id, provider))
        self.vault.put_session(user_id, provider, key, reference)
        return self.status(user_id, provider)

    def delete(self, user_id: str, provider: str) -> Dict:
        if provider not in HOSTED:
            raise Invalid("Unknown provider.")
        self.store.execute("DELETE FROM coding_credentials WHERE user_id = ? AND provider = ?", (user_id, provider))
        self.vault.drop_session(user_id, provider)
        return self.status(user_id, provider)

    def status(self, user_id: str, provider: str) -> Dict:
        row = self.store.one("SELECT credential_ref, created_at, verified_at, last_error FROM coding_credentials "
                             "WHERE user_id = ? AND provider = ?", (user_id, provider))
        if row is not None:
            return {"provider": provider, "configured": True, "storage": "encrypted", "saved_at": row["created_at"],
                    "verified_at": row["verified_at"] or "", "last_error": row["last_error"] or "", "expires_at": ""}
        session = self.vault.session(user_id, provider)
        if session is not None:
            return {"provider": provider, "configured": True, "storage": "session", "saved_at": "",
                    "verified_at": "", "last_error": "", "expires_at": session.expires_iso}
        return {"provider": provider, "configured": False, "storage": "none", "saved_at": "", "verified_at": "",
                "last_error": "", "expires_at": ""}

    def open(self, user_id: str, provider: str) -> Tuple[Secret, str]:
        """The key and its reference, for one call or one turn; never cached elsewhere."""
        row = self.store.one("SELECT credential_ref, sealed FROM coding_credentials WHERE user_id = ? AND provider = ?",
                             (user_id, provider))
        if row is not None:
            try:
                return self.vault.open(row["sealed"], _associated(user_id, provider)), row["credential_ref"]
            except WrappingKeyUnavailable:
                raise SetupRequired("The saved key cannot be opened on this machine (the wrapping key changed). "
                                    "Enter the key again.") from None
        session = self.vault.session(user_id, provider)
        if session is not None:
            return session.secret, session.reference
        raise SetupRequired(f"Add an API key for {provider} in Coding settings first.")

    def reference(self, user_id: str, provider: str) -> str | None:
        row = self.store.one("SELECT credential_ref FROM coding_credentials WHERE user_id = ? AND provider = ?",
                             (user_id, provider))
        if row is not None:
            return row["credential_ref"]
        session = self.vault.session(user_id, provider)
        return session.reference if session else None

    def record_check(self, user_id: str, provider: str, error_code: str = "") -> None:
        if error_code:
            self.store.execute("UPDATE coding_credentials SET last_error = ? WHERE user_id = ? AND provider = ?",
                               (error_code, user_id, provider))
        else:
            self.store.execute("UPDATE coding_credentials SET verified_at = ?, last_error = NULL WHERE user_id = ? "
                               "AND provider = ?", (now(), user_id, provider))


class ProfileService:
    """The user's active provider and model, versioned so a turn pins what was selected when it was submitted."""

    def __init__(self, store: CodingStore) -> None:
        self.store = store

    def get(self, user_id: str) -> Dict:
        row = self.store.one("SELECT * FROM coding_profiles WHERE user_id = ?", (user_id,))
        return row or {"user_id": user_id, "provider": "", "model_id": "", "version": 0, "updated_at": ""}

    def set(self, user_id: str, provider: str, model_id: str, expected_version: int | None) -> Dict:
        if provider not in PROVIDERS:
            raise Invalid("Unknown provider.")
        model_id = (model_id or "").strip()
        if not model_id or len(model_id) > 200 or not re.match(r"^[A-Za-z0-9._:/\-]+$", model_id):
            raise Invalid("Choose a model.")
        with self.store.transaction():
            current = self.get(user_id)
            if expected_version is not None and expected_version != int(current["version"]):
                raise Stale("The model selection changed in another tab; reload settings.")
            self.store.execute(
                "INSERT INTO coding_profiles (user_id, provider, model_id, version, updated_at) VALUES (?,?,?,?,?) "
                "ON CONFLICT (user_id) DO UPDATE SET provider = excluded.provider, model_id = excluded.model_id, "
                "version = coding_profiles.version + 1, updated_at = excluded.updated_at",
                (user_id, provider, model_id, 1, now()))
            self.store.execute("INSERT OR REPLACE INTO coding_provider_models (user_id, provider, model_id) VALUES (?,?,?)",
                               (user_id, provider, model_id))
        return self.get(user_id)

    def remembered(self, user_id: str) -> Dict[str, str]:
        return {r["provider"]: r["model_id"] for r in self.store.all(
            "SELECT provider, model_id FROM coding_provider_models WHERE user_id = ?", (user_id,))}
