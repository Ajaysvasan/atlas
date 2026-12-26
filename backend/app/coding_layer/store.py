"""The coding layer's durable records: one SQLite file of its own, migrated by version.

Kept apart from thinking memory on purpose (no shared tables, no foreign keys
into memory_layer.db or PostgreSQL). Every child row carries its owner and
references its parent by (id, user_id), so a row can never point at another
user's parent. Owner modules keep their own queries; this module holds the
schema, the migrations and a serialised connection.
"""

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List

from config import get_logger

logger = get_logger(__name__)

MIGRATIONS: List[str] = [
    # 1: the initial schema
    """
    CREATE TABLE coding_workspaces (
        workspace_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ('standalone', 'project')),
        state TEXT NOT NULL,
        display_name TEXT NOT NULL,
        root_id TEXT,
        relative_path TEXT,
        private_dir TEXT NOT NULL,
        revision INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'active',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        last_opened_at TEXT NOT NULL,
        client_request_id TEXT,
        promotion_json TEXT,
        UNIQUE (workspace_id, user_id),
        UNIQUE (user_id, client_request_id)
    );
    CREATE INDEX coding_workspaces_recent ON coding_workspaces (user_id, last_opened_at DESC, workspace_id);

    CREATE TABLE coding_roots (
        root_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        display_name TEXT NOT NULL,
        canonical_path TEXT NOT NULL,
        granted_at TEXT NOT NULL,
        revoked_at TEXT,
        UNIQUE (user_id, canonical_path)
    );

    CREATE TABLE coding_sessions (
        session_id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        title TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'active',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        client_request_id TEXT,
        UNIQUE (session_id, user_id),
        UNIQUE (user_id, client_request_id),
        FOREIGN KEY (workspace_id, user_id) REFERENCES coding_workspaces (workspace_id, user_id)
    );
    CREATE INDEX coding_sessions_recent ON coding_sessions (user_id, updated_at DESC, session_id);
    CREATE INDEX coding_sessions_workspace ON coding_sessions (workspace_id, updated_at DESC);

    CREATE TABLE coding_history (
        history_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        request TEXT NOT NULL,
        response TEXT NOT NULL DEFAULT '',
        segments_json TEXT NOT NULL DEFAULT '[]',
        status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        completed_at TEXT,
        run_id TEXT,
        correlation_id TEXT,
        provider TEXT,
        model_id TEXT,
        changeset_id TEXT,
        error_code TEXT,
        files_json TEXT NOT NULL DEFAULT '[]',
        UNIQUE (history_id, user_id),
        FOREIGN KEY (session_id, user_id) REFERENCES coding_sessions (session_id, user_id)
    );
    CREATE INDEX coding_history_session ON coding_history (session_id, created_at, history_id);

    CREATE TABLE coding_artifacts (
        artifact_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        history_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        language TEXT NOT NULL DEFAULT '',
        content TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (history_id, user_id) REFERENCES coding_history (history_id, user_id)
    );

    CREATE TABLE coding_runs (
        run_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        workspace_id TEXT NOT NULL,
        client_request_id TEXT NOT NULL,
        payload_sha TEXT NOT NULL,
        status TEXT NOT NULL,
        provider TEXT NOT NULL,
        model_id TEXT NOT NULL,
        profile_version INTEGER NOT NULL,
        credential_ref TEXT,
        correlation_id TEXT NOT NULL,
        history_id TEXT NOT NULL,
        changeset_id TEXT,
        error_code TEXT,
        message TEXT,
        cancel_requested INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        finished_at TEXT,
        last_sequence INTEGER NOT NULL DEFAULT 0,
        UNIQUE (user_id, client_request_id),
        FOREIGN KEY (session_id, user_id) REFERENCES coding_sessions (session_id, user_id)
    );
    CREATE INDEX coding_runs_active ON coding_runs (session_id, status);

    CREATE TABLE coding_run_events (
        run_id TEXT NOT NULL REFERENCES coding_runs (run_id) ON DELETE CASCADE,
        sequence INTEGER NOT NULL,
        type TEXT NOT NULL,
        created_at TEXT NOT NULL,
        text TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT '',
        paths_json TEXT NOT NULL DEFAULT '[]',
        terminal INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (run_id, sequence)
    );

    CREATE TABLE coding_changesets (
        changeset_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        workspace_id TEXT NOT NULL,
        revision INTEGER NOT NULL,
        state TEXT NOT NULL,
        summary TEXT NOT NULL,
        manifest_json TEXT NOT NULL,
        warnings_json TEXT NOT NULL DEFAULT '[]',
        run_id TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        applied_at TEXT,
        FOREIGN KEY (session_id, user_id) REFERENCES coding_sessions (session_id, user_id)
    );
    CREATE INDEX coding_changesets_session ON coding_changesets (session_id, state);

    CREATE TABLE coding_journal (
        changeset_id TEXT PRIMARY KEY REFERENCES coding_changesets (changeset_id),
        revision INTEGER NOT NULL,
        state TEXT NOT NULL,
        entries_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );

    CREATE TABLE coding_profiles (
        user_id TEXT PRIMARY KEY,
        provider TEXT NOT NULL DEFAULT '',
        model_id TEXT NOT NULL DEFAULT '',
        version INTEGER NOT NULL DEFAULT 0,
        updated_at TEXT NOT NULL
    );

    CREATE TABLE coding_provider_models (
        user_id TEXT NOT NULL,
        provider TEXT NOT NULL,
        model_id TEXT NOT NULL,
        PRIMARY KEY (user_id, provider)
    );

    CREATE TABLE coding_credentials (
        credential_ref TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        provider TEXT NOT NULL,
        sealed BLOB NOT NULL,
        created_at TEXT NOT NULL,
        verified_at TEXT,
        last_error TEXT,
        UNIQUE (user_id, provider)
    );

    CREATE TABLE coding_consents (
        workspace_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        provider TEXT NOT NULL,
        granted_at TEXT NOT NULL,
        PRIMARY KEY (workspace_id, provider),
        FOREIGN KEY (workspace_id, user_id) REFERENCES coding_workspaces (workspace_id, user_id)
    );

    CREATE TABLE coding_downloads (
        download_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        model_key TEXT NOT NULL,
        state TEXT NOT NULL,
        bytes_done INTEGER NOT NULL DEFAULT 0,
        bytes_total INTEGER NOT NULL DEFAULT 0,
        error_code TEXT NOT NULL DEFAULT '',
        message TEXT NOT NULL DEFAULT '',
        resumed INTEGER NOT NULL DEFAULT 0,
        client_request_id TEXT,
        started_at TEXT NOT NULL,
        finished_at TEXT,
        UNIQUE (user_id, client_request_id)
    );

    CREATE TABLE coding_snapshots (
        snapshot_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        label TEXT NOT NULL,
        summary TEXT NOT NULL,
        refs_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        FOREIGN KEY (session_id, user_id) REFERENCES coding_sessions (session_id, user_id)
    );
    """,
]


class CodingStore:
    """One connection, serialised by a lock; writes go through `transaction()` (BEGIN IMMEDIATE)."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                self.path.parent.chmod(0o700)
            except OSError:
                pass
        self.__lock = threading.RLock()
        self.__depth = 0
        self.__connection = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None,
                                            timeout=10.0)
        self.__connection.row_factory = sqlite3.Row
        self.__connection.execute("PRAGMA foreign_keys = ON")
        if str(path) != ":memory:":
            self.__connection.execute("PRAGMA journal_mode = WAL")
            self.__connection.execute("PRAGMA synchronous = NORMAL")
            try:
                self.path.chmod(0o600)
            except OSError:
                pass
        self.migrate()

    @property
    def version(self) -> int:
        return int(self.__connection.execute("PRAGMA user_version").fetchone()[0])

    def migrate(self) -> int:
        with self.__lock:
            current = self.version
            if current > len(MIGRATIONS):
                raise RuntimeError(f"coding.db is at schema {current}, newer than this Atlas ({len(MIGRATIONS)})")
            for number in range(current, len(MIGRATIONS)):
                self.__connection.execute("BEGIN IMMEDIATE")
                try:
                    for statement in _statements(MIGRATIONS[number]):
                        self.__connection.execute(statement)
                    self.__connection.execute(f"PRAGMA user_version = {number + 1}")
                    self.__connection.execute("COMMIT")
                except BaseException:
                    self.__connection.execute("ROLLBACK")
                    raise
                logger.info("coding.db migrated to schema %d", number + 1)
            return self.version

    @contextmanager
    def transaction(self) -> Iterator["CodingStore"]:
        with self.__lock:
            if self.__depth:
                self.__depth += 1
                try:
                    yield self
                finally:
                    self.__depth -= 1
                return
            self.__connection.execute("BEGIN IMMEDIATE")
            self.__depth = 1
            try:
                yield self
            except BaseException:
                self.__depth = 0
                self.__connection.execute("ROLLBACK")
                raise
            self.__depth = 0
            self.__connection.execute("COMMIT")

    def execute(self, sql: str, args: Iterable[Any] = ()) -> int:
        with self.__lock:
            return self.__connection.execute(sql, tuple(args)).rowcount

    def one(self, sql: str, args: Iterable[Any] = ()) -> Dict[str, Any] | None:
        with self.__lock:
            row = self.__connection.execute(sql, tuple(args)).fetchone()
        return dict(row) if row is not None else None

    def all(self, sql: str, args: Iterable[Any] = ()) -> List[Dict[str, Any]]:
        with self.__lock:
            return [dict(row) for row in self.__connection.execute(sql, tuple(args)).fetchall()]

    def close(self) -> None:
        with self.__lock:
            self.__connection.close()


def _statements(script: str) -> List[str]:
    """Splits a migration on `;` at line ends; the schema has no `;` inside strings."""
    return [part.strip() for part in script.split(";\n") if part.strip()]
