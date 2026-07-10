"""SQLite Database Manager to persist Chat Sessions and Messages."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from configs import config

class SQLiteDB:
    def __init__(self):
        db_path = Path(config.paths.sqlite_db)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn_str = str(db_path)
        self.init_db()

    def _get_connection(self):
        conn = sqlite3.connect(self.conn_str)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self):
        """Create tables for sessions and messages if they do not exist."""
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE CASCADE
                )
                """
            )
            conn.commit()
            print(f"[sqlite] Initialized Chat History DB at {self.conn_str}")

    def create_session(self, session_id: str, title: str) -> bool:
        """Create a new chat session."""
        try:
            with self._get_connection() as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO sessions (session_id, title) VALUES (?, ?)",
                    (session_id, title)
                )
                conn.commit()
                return True
        except Exception as e:
            print(f"[sqlite] Error creating session: {e}")
            return False

    def add_message(self, session_id: str, role: str, content: str, sources: list[dict] | None = None) -> bool:
        """Append a message to a session."""
        sources_str = json.dumps(sources, ensure_ascii=False) if sources else None
        try:
            with self._get_connection() as conn:
                conn.execute(
                    "INSERT INTO messages (session_id, role, content, sources) VALUES (?, ?, ?, ?)",
                    (session_id, role, content, sources_str)
                )
                conn.commit()
                return True
        except Exception as e:
            print(f"[sqlite] Error adding message: {e}")
            return False

    def get_messages(self, session_id: str) -> list[dict]:
        """Fetch all messages from a session ordered by timestamp."""
        try:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    "SELECT role, content, sources, timestamp FROM messages WHERE session_id = ? ORDER BY timestamp ASC",
                    (session_id,)
                )
                rows = cursor.fetchall()
                messages = []
                for r in rows:
                    sources = json.loads(r["sources"]) if r["sources"] else []
                    messages.append({
                        "role": r["role"],
                        "content": r["content"],
                        "sources": sources,
                        "timestamp": r["timestamp"]
                    })
                return messages
        except Exception as e:
            print(f"[sqlite] Error getting messages: {e}")
            return []

    def get_all_sessions(self) -> list[dict]:
        """Fetch all sessions ordered by creation date desc."""
        try:
            with self._get_connection() as conn:
                cursor = conn.execute("SELECT session_id, title, created_at FROM sessions ORDER BY created_at DESC")
                rows = cursor.fetchall()
                return [{"session_id": r["session_id"], "title": r["title"], "created_at": r["created_at"]} for r in rows]
        except Exception as e:
            print(f"[sqlite] Error getting sessions: {e}")
            return []


def get_sqlite_db() -> SQLiteDB:
    return SQLiteDB()
