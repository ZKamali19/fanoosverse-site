"""
Session and message storage for the chat API (core/api), using SQLite.

SQLite needs no extra service and almost no memory, which suits the
4 GB server. Every call opens its own short-lived connection, so the store is
safe to use from the API's worker threads and from several worker processes
(WAL mode allows concurrent readers).
"""

import json
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path


class ChatStore:
    """Stores chat sessions and their messages."""

    def __init__(self, path):
        self.path = str(path)
        parent = Path(self.path).parent
        parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL
                        REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_session
                    ON messages(session_id, id);
                """
            )

    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def create_session(self):
        session_id = uuid.uuid4().hex
        now = time.time()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO sessions (id, created_at, updated_at) "
                "VALUES (?, ?, ?)", (session_id, now, now))
        return session_id

    def session_exists(self, session_id):
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT 1 FROM sessions WHERE id = ?",
                               (session_id,)).fetchone()
        return row is not None

    def add_exchange(self, session_id, user_text, answer_text, sources):
        """Store the user message and the answer together; return answer id."""
        now = time.time()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, sources, "
                "created_at) VALUES (?, 'user', ?, '[]', ?)",
                (session_id, user_text, now))
            cursor = conn.execute(
                "INSERT INTO messages (session_id, role, content, sources, "
                "created_at) VALUES (?, 'assistant', ?, ?, ?)",
                (session_id, answer_text,
                 json.dumps(sources, ensure_ascii=False), now))
            conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?",
                         (now, session_id))
            return cursor.lastrowid

    def get_messages(self, session_id, limit=200):
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, role, content, sources, created_at FROM "
                "(SELECT * FROM messages WHERE session_id = ? "
                "ORDER BY id DESC LIMIT ?) ORDER BY id ASC",
                (session_id, limit)).fetchall()
        return [
            {"id": row["id"], "role": row["role"], "content": row["content"],
             "sources": json.loads(row["sources"]),
             "created_at": row["created_at"]}
            for row in rows
        ]

    def delete_session(self, session_id):
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute("DELETE FROM sessions WHERE id = ?",
                                  (session_id,))
        return cursor.rowcount > 0

    def purge_older_than(self, days):
        """Delete sessions not updated for the given number of days."""
        if days <= 0:
            return 0
        cutoff = time.time() - days * 86400
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute("DELETE FROM sessions WHERE updated_at < ?",
                                  (cutoff,))
        return cursor.rowcount
