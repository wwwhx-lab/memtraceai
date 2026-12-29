import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .llm import Vector
from .models import ExtractedMemory

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('EVENT', 'FACT', 'PREFERENCE')),
    content TEXT NOT NULL,
    importance REAL NOT NULL,
    entities TEXT,
    embedding BLOB,
    status TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'archived', 'superseded')),
    conflict_flag INTEGER NOT NULL DEFAULT 0,
    pending_embedding INTEGER NOT NULL DEFAULT 0,
    reinforced_count INTEGER NOT NULL DEFAULT 0,
    version_no INTEGER NOT NULL DEFAULT 1,
    supersedes_id INTEGER,
    last_access_at TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_memories_agent_status
    ON memories (agent_id, status);
CREATE TABLE IF NOT EXISTS memory_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id INTEGER NOT NULL,
    version_no INTEGER NOT NULL,
    content_snapshot TEXT,
    decision TEXT,
    decision_span_id INTEGER,
    supersedes_version_id INTEGER,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS spans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL,
    parent_span_id INTEGER,
    name TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'native',
    attributes TEXT,
    status TEXT NOT NULL DEFAULT 'ok',
    start_ts TEXT,
    end_ts TEXT
);
"""


@dataclass(frozen=True)
class MemoryRecord:
    id: int
    content: str
    kind: str
    importance: float
    embedding: Vector
    last_access_at: datetime | None
    created_at: datetime


class SQLiteStore:
    def __init__(self, path: str | Path) -> None:
        self._path = str(path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def list_active(
        self,
        agent_id: str,
        conn: sqlite3.Connection | None = None,
    ) -> list[MemoryRecord]:
        if conn is not None:
            return self._list_active(agent_id, conn)
        with self._lock:
            return self._list_active(agent_id, self._conn)

    def _list_active(
        self,
        agent_id: str,
        conn: sqlite3.Connection,
    ) -> list[MemoryRecord]:
        rows = conn.execute(
            """
            SELECT id, content, kind, importance, embedding,
                   last_access_at, created_at
            FROM memories
            WHERE agent_id = ? AND status = 'active'
              AND embedding IS NOT NULL AND pending_embedding = 0
            ORDER BY id
            """,
            (agent_id,),
        ).fetchall()
        return [self._to_record(row) for row in rows]

    def insert(
        self,
        conn: sqlite3.Connection,
        agent_id: str,
        memory: ExtractedMemory,
        embedding: Vector | None,
        conflict_flag: bool,
        pending_embedding: bool,
        now: datetime,
    ) -> int:
        blob = None if embedding is None else np.asarray(
            embedding,
            dtype=np.float32,
        ).tobytes()
        cursor = conn.execute(
            """
            INSERT INTO memories (
                agent_id, kind, content, importance, entities, embedding,
                conflict_flag, pending_embedding, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                agent_id,
                memory.kind.value,
                memory.content,
                memory.importance,
                json.dumps(memory.entities, ensure_ascii=False),
                blob,
                int(conflict_flag),
                int(pending_embedding),
                now.isoformat(),
            ),
        )
        assert cursor.lastrowid is not None
        return int(cursor.lastrowid)

    def reinforce(
        self,
        conn: sqlite3.Connection,
        memory_id: int,
        now: datetime,
    ) -> None:
        conn.execute(
            """
            UPDATE memories
            SET reinforced_count = reinforced_count + 1, last_access_at = ?
            WHERE id = ?
            """,
            (now.isoformat(), memory_id),
        )

    def reinforce_many(self, memory_ids: list[int], now: datetime) -> None:
        if not memory_ids:
            return
        with self.transaction() as conn:
            conn.executemany(
                """
                UPDATE memories
                SET reinforced_count = reinforced_count + 1, last_access_at = ?
                WHERE id = ?
                """,
                [(now.isoformat(), memory_id) for memory_id in memory_ids],
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _to_record(row: sqlite3.Row) -> MemoryRecord:
        created_at = _parse_time(row["created_at"])
        assert created_at is not None
        return MemoryRecord(
            id=int(row["id"]),
            content=str(row["content"]),
            kind=str(row["kind"]),
            importance=float(row["importance"]),
            embedding=np.frombuffer(row["embedding"], dtype=np.float32).copy(),
            last_access_at=_parse_time(row["last_access_at"]),
            created_at=created_at,
        )


def _parse_time(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)
