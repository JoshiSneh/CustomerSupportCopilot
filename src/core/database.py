"""
Database management for the Customer Support Copilot application.

This module provides a SQLite-based data access layer for conversations,
messages, citations, retrieval events, and agent tool call tracking.
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from uuid import uuid4


def get_utc_timestamp() -> str:
    """Return current UTC timestamp in ISO format."""
    return datetime.now(timezone.utc).isoformat()


class SupportDatabase:
    """
    SQLite database for support conversations and related data.

    Manages:
    - Conversations and messages
    - Staff preferences
    - Retrieval citations and agent tool call tracking
    """

    def __init__(self, database_path: Path):
        """
        Initialize database connection.

        Args:
            database_path: Path to SQLite database file
        """
        self.path = Path(database_path)

    def initialize_schema(self) -> None:
        """Create all database tables and indexes if they don't exist."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    staff_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id),
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'completed',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_messages_conversation
                    ON messages(conversation_id, created_at);

                CREATE TABLE IF NOT EXISTS staff_preferences (
                    staff_id TEXT PRIMARY KEY,
                    response_style TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS retrieval_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id),
                    request_id TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_retrieval_events_request
                    ON retrieval_events(conversation_id, request_id);

                CREATE TABLE IF NOT EXISTS agent_tool_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id),
                    request_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    allowed INTEGER NOT NULL CHECK(allowed IN (0, 1)),
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_agent_tool_calls_request
                    ON agent_tool_calls(conversation_id, request_id, tool_name);
            """)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """
        Provide a database connection with automatic transaction management.

        Yields:
            sqlite3.Connection: Database connection with row factory enabled
        """
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def create_conversation(self, staff_id: str, title: str = "New support case") -> dict:
        """Create a new conversation."""
        item = {
            "id": str(uuid4()),
            "staff_id": staff_id,
            "title": title[:120],
            "created_at": get_utc_timestamp()
        }
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO conversations VALUES (?, ?, ?, ?, ?)",
                (item["id"], staff_id, item["title"], item["created_at"], item["created_at"])
            )
        return item

    def verify_conversation_ownership(self, conversation_id: str, staff_id: str) -> bool:
        """Check if a conversation belongs to the given staff member."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM conversations WHERE id=? AND staff_id=?",
                (conversation_id, staff_id)
            ).fetchone()
        return row is not None

    def save_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        citations: list[dict] | None = None,
        status: str = "completed"
    ) -> dict:
        """Save a message (user or assistant) to a conversation."""
        item = {
            "id": str(uuid4()),
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "citations": citations or [],
            "status": status,
            "created_at": get_utc_timestamp()
        }
        with self.connection() as conn:
            conn.execute(
                """INSERT INTO messages
                (id, conversation_id, role, content, citations_json, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    item["id"], conversation_id, role, content,
                    json.dumps(item["citations"], ensure_ascii=False),
                    status, item["created_at"]
                )
            )
            # Update conversation title from first user message
            if role == "user":
                suggested_title = " ".join(content.split())[:72] or "New support case"
                conn.execute(
                    """UPDATE conversations
                    SET updated_at=?,
                        title=CASE WHEN title='New support case' THEN ? ELSE title END
                    WHERE id=?""",
                    (item["created_at"], suggested_title, conversation_id)
                )
            else:
                conn.execute(
                    "UPDATE conversations SET updated_at=? WHERE id=?",
                    (item["created_at"], conversation_id)
                )
        return item

    def delete_conversation(self, conversation_id: str, staff_id: str) -> bool:
        """Delete a conversation and all associated data."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM conversations WHERE id=? AND staff_id=?",
                (conversation_id, staff_id),
            ).fetchone()
            if row is None:
                return False

            # Delete all related records
            conn.execute("DELETE FROM retrieval_events WHERE conversation_id=?", (conversation_id,))
            conn.execute("DELETE FROM agent_tool_calls WHERE conversation_id=?", (conversation_id,))
            # Clean up rows from the removed mock/approval schema if this is an older database.
            legacy_tables = {
                row["name"] for row in conn.execute(
                    """SELECT name FROM sqlite_master WHERE type='table'
                    AND name IN ('mock_ticket_updates', 'pending_approvals')"""
                ).fetchall()
            }
            if "mock_ticket_updates" in legacy_tables:
                conn.execute(
                    "DELETE FROM mock_ticket_updates WHERE conversation_id=?",
                    (conversation_id,),
                )
            if "pending_approvals" in legacy_tables:
                conn.execute(
                    "DELETE FROM pending_approvals WHERE conversation_id=?",
                    (conversation_id,),
                )
            conn.execute("DELETE FROM messages WHERE conversation_id=?", (conversation_id,))
            conn.execute(
                "DELETE FROM conversations WHERE id=? AND staff_id=?",
                (conversation_id, staff_id)
            )
        return True

    def list_conversations(self, staff_id: str, limit: int = 25) -> list[dict]:
        """List recent conversations for a staff member."""
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")

        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at,
                       (SELECT m.content FROM messages AS m
                        WHERE m.conversation_id = c.id AND m.role = 'user'
                        ORDER BY m.created_at DESC, m.rowid DESC LIMIT 1) AS preview,
                       (SELECT COUNT(*) FROM messages AS m
                        WHERE m.conversation_id = c.id) AS message_count
                FROM conversations AS c
                WHERE c.staff_id = ?
                  AND EXISTS (
                      SELECT 1 FROM messages AS m
                      WHERE m.conversation_id = c.id
                  )
                ORDER BY c.updated_at DESC, c.created_at DESC
                LIMIT ?
                """,
                (staff_id, limit)
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, conversation_id: str, staff_id: str) -> dict | None:
        """Get a single conversation with all messages and citations."""
        with self.connection() as conn:
            conversation = conn.execute(
                "SELECT * FROM conversations WHERE id=? AND staff_id=?",
                (conversation_id, staff_id)
            ).fetchone()
            if conversation is None:
                return None

            rows = conn.execute(
                """SELECT id, conversation_id, role, content, citations_json, status, created_at
                FROM messages WHERE conversation_id=? ORDER BY created_at, rowid""",
                (conversation_id,)
            ).fetchall()

        messages = []
        for row in rows:
            item = dict(row)
            item["citations"] = json.loads(item.pop("citations_json"))
            messages.append(item)

        return {**dict(conversation), "messages": messages}

    # Retrieval citation tracking methods
    def clear_retrieval_citations(self, conversation_id: str, request_id: str) -> None:
        """Clear temporary retrieval citations for a request."""
        with self.connection() as conn:
            conn.execute(
                "DELETE FROM retrieval_events WHERE conversation_id=? AND request_id=?",
                (conversation_id, request_id)
            )

    def record_retrieval_citations(
        self, conversation_id: str, request_id: str, citations: list[dict]
    ) -> None:
        """Record retrieval citations temporarily during a request."""
        if not citations:
            return
        with self.connection() as conn:
            conn.execute(
                """INSERT INTO retrieval_events
                (conversation_id, request_id, citations_json, created_at)
                VALUES (?, ?, ?, ?)""",
                (conversation_id, request_id, json.dumps(citations, ensure_ascii=False), get_utc_timestamp())
            )

    def consume_retrieval_citations(self, conversation_id: str, request_id: str) -> list[dict]:
        """Get and delete retrieval citations for a request."""
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT citations_json FROM retrieval_events
                WHERE conversation_id=? AND request_id=? ORDER BY id""",
                (conversation_id, request_id)
            ).fetchall()
            conn.execute(
                "DELETE FROM retrieval_events WHERE conversation_id=? AND request_id=?",
                (conversation_id, request_id)
            )

        # Deduplicate by doc_id
        unique_citations = {}
        for row in rows:
            for citation in json.loads(row["citations_json"]):
                unique_citations.setdefault(citation["doc_id"], citation)
        return list(unique_citations.values())

    # Agent tool call tracking methods
    def clear_agent_tool_calls(self, conversation_id: str, request_id: str) -> None:
        """Clear temporary agent tool call records."""
        with self.connection() as conn:
            conn.execute(
                "DELETE FROM agent_tool_calls WHERE conversation_id=? AND request_id=?",
                (conversation_id, request_id)
            )

    def claim_agent_tool_call(
        self, conversation_id: str, request_id: str, tool_name: str, limit: int
    ) -> bool:
        """
        Check if a tool can be called (rate limiting).

        Returns True if the tool is allowed to run, False if limit reached.
        """
        if not conversation_id or not request_id or limit < 1:
            return False

        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """SELECT COUNT(*) AS calls FROM agent_tool_calls
                WHERE conversation_id=? AND request_id=? AND tool_name=? AND allowed=1""",
                (conversation_id, request_id, tool_name)
            ).fetchone()

            allowed = int(row["calls"]) < limit
            conn.execute(
                """INSERT INTO agent_tool_calls
                (conversation_id, request_id, tool_name, allowed, created_at)
                VALUES (?, ?, ?, ?, ?)""",
                (conversation_id, request_id, tool_name, int(allowed), get_utc_timestamp())
            )
        return allowed

    def consume_agent_tool_call_stats(self, conversation_id: str, request_id: str) -> dict:
        """Get tool call statistics and clear tracking records."""
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT tool_name, COUNT(*) AS attempts, SUM(allowed) AS executed
                FROM agent_tool_calls
                WHERE conversation_id=? AND request_id=?
                GROUP BY tool_name""",
                (conversation_id, request_id)
            ).fetchall()
            conn.execute(
                "DELETE FROM agent_tool_calls WHERE conversation_id=? AND request_id=?",
                (conversation_id, request_id)
            )

        return {
            row["tool_name"]: {
                "attempts": int(row["attempts"]),
                "executed": int(row["executed"] or 0),
                "blocked": int(row["attempts"] - (row["executed"] or 0))
            }
            for row in rows
        }

    # Staff preferences methods
    def get_staff_preference(self, staff_id: str) -> str:
        """Get staff member's response style preference."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT response_style FROM staff_preferences WHERE staff_id=?",
                (staff_id,)
            ).fetchone()
        return row["response_style"] if row else "clear and concise"

    def set_staff_preference(self, staff_id: str, response_style: str) -> None:
        """Set staff member's response style preference."""
        with self.connection() as conn:
            conn.execute(
                """INSERT INTO staff_preferences VALUES (?, ?, ?)
                ON CONFLICT(staff_id) DO UPDATE SET
                    response_style=excluded.response_style,
                    updated_at=excluded.updated_at""",
                (staff_id, response_style, get_utc_timestamp())
            )

