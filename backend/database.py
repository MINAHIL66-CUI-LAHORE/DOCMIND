"""SQLite storage: threads, documents, pages, chunks (+ FTS5 keyword index) and messages.

Passage embeddings are not stored here; they live in the Qdrant vector database (``vectorstore.py``).

Every public method opens its own short-lived connection, so the class is safe
to share between FastAPI's worker threads and streaming generators.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

DEFAULT_TITLE = "New thread"

SCHEMA = """
CREATE TABLE IF NOT EXISTS threads (
    id         TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id          TEXT PRIMARY KEY,
    thread_id   TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
    filename    TEXT NOT NULL,
    sha256      TEXT NOT NULL,
    size_bytes  INTEGER NOT NULL,
    page_count  INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    char_count  INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    UNIQUE (thread_id, sha256)
);

CREATE TABLE IF NOT EXISTS pages (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    text        TEXT NOT NULL,
    PRIMARY KEY (document_id, page_number)
);

CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    thread_id   TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page_start  INTEGER NOT NULL,
    page_end    INTEGER NOT NULL,
    text        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_thread ON chunks(thread_id);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id, chunk_index);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    content='chunks',
    content_rowid='id',
    tokenize='porter unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id  TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content    TEXT NOT NULL,
    sources    TEXT,
    model      TEXT,
    latency_ms INTEGER,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages(thread_id, id);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_id() -> str:
    return uuid.uuid4().hex


class Database:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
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

    # ------------------------------------------------------------------ threads
    def create_thread(self, title: str | None = None) -> dict[str, Any]:
        now = utcnow()
        thread_id = new_id()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO threads (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (thread_id, (title or DEFAULT_TITLE).strip() or DEFAULT_TITLE, now, now),
            )
        return self.get_thread(thread_id)  # type: ignore[return-value]

    _THREAD_SELECT = """
        SELECT t.id, t.title, t.created_at, t.updated_at,
               (SELECT COUNT(*) FROM documents d WHERE d.thread_id = t.id) AS document_count,
               (SELECT COUNT(*) FROM messages m WHERE m.thread_id = t.id)  AS message_count
        FROM threads t
    """

    def list_threads(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(self._THREAD_SELECT + " ORDER BY t.updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(self._THREAD_SELECT + " WHERE t.id = ?", (thread_id,)).fetchone()
        return dict(row) if row else None

    def rename_thread(self, thread_id: str, title: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE threads SET title = ?, updated_at = ? WHERE id = ?",
                (title.strip() or DEFAULT_TITLE, utcnow(), thread_id),
            )

    def delete_thread(self, thread_id: str) -> bool:
        with self.connect() as conn:
            # Explicit deletes keep the FTS index in sync regardless of cascade/trigger order.
            conn.execute("DELETE FROM chunks WHERE thread_id = ?", (thread_id,))
            cur = conn.execute("DELETE FROM threads WHERE id = ?", (thread_id,))
            return cur.rowcount > 0

    def _touch(self, conn: sqlite3.Connection, thread_id: str) -> None:
        conn.execute("UPDATE threads SET updated_at = ? WHERE id = ?", (utcnow(), thread_id))

    # ---------------------------------------------------------------- documents
    def find_document_by_hash(self, thread_id: str, sha256: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE thread_id = ? AND sha256 = ?", (thread_id, sha256)
            ).fetchone()
        return dict(row) if row else None

    def add_document(
        self,
        thread_id: str,
        *,
        filename: str,
        sha256: str,
        size_bytes: int,
        pages: Sequence[str],
        chunks: Sequence[Any],
    ) -> dict[str, Any]:
        """Store a document, its page texts and its chunks in one transaction (vectors live in Qdrant)."""
        doc_id = new_id()
        char_count = sum(len(p) for p in pages)
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO documents
                   (id, thread_id, filename, sha256, size_bytes, page_count, chunk_count, char_count, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (doc_id, thread_id, filename, sha256, size_bytes, len(pages), len(chunks), char_count, utcnow()),
            )
            conn.executemany(
                "INSERT INTO pages (document_id, page_number, text) VALUES (?, ?, ?)",
                [(doc_id, i + 1, text) for i, text in enumerate(pages)],
            )
            chunk_ids: list[int] = []
            for c in chunks:
                cur = conn.execute(
                    """INSERT INTO chunks (document_id, thread_id, chunk_index, page_start, page_end, text)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (doc_id, thread_id, c.index, c.page_start, c.page_end, c.text),
                )
                chunk_ids.append(cur.lastrowid)
            self._touch(conn, thread_id)
        return self.get_document(doc_id)  # type: ignore[return-value]

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def list_documents(self, thread_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE thread_id = ? ORDER BY created_at", (thread_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, thread_id: str, doc_id: str) -> bool:
        with self.connect() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            cur = conn.execute("DELETE FROM documents WHERE id = ? AND thread_id = ?", (doc_id, thread_id))
            if cur.rowcount:
                self._touch(conn, thread_id)
            return cur.rowcount > 0

    def get_pages(self, doc_id: str, start: int, end: int) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT page_number, text FROM pages
                   WHERE document_id = ? AND page_number BETWEEN ? AND ?
                   ORDER BY page_number""",
                (doc_id, start, end),
            ).fetchall()
        return [dict(r) for r in rows]

    def first_chunks(self, thread_id: str, limit: int = 3) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT c.id AS chunk_id, c.document_id, d.filename, c.page_start, c.page_end, c.text
                   FROM chunks c JOIN documents d ON d.id = c.document_id
                   WHERE c.thread_id = ? AND c.chunk_index = 0
                   ORDER BY d.created_at LIMIT ?""",
                (thread_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def search_chunks(
        self, thread_id: str, fts_query: str, limit: int = 6, document_id: str | None = None
    ) -> list[dict[str, Any]]:
        sql = """
            SELECT c.id AS chunk_id, c.document_id, d.filename, c.page_start, c.page_end,
                   c.chunk_index, c.text, bm25(chunks_fts) AS rank
            FROM chunks_fts
            JOIN chunks c    ON c.id = chunks_fts.rowid
            JOIN documents d ON d.id = c.document_id
            WHERE chunks_fts MATCH ? AND c.thread_id = ?
        """
        params: list[Any] = [fts_query, thread_id]
        if document_id:
            sql += " AND c.document_id = ?"
            params.append(document_id)
        sql += " ORDER BY rank LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def chunk_ids_for_document(self, doc_id: str) -> list[int]:
        """Chunk ids of a document in reading order (the ids used as Qdrant ids)."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id FROM chunks WHERE document_id = ? ORDER BY chunk_index", (doc_id,)
            ).fetchall()
        return [r[0] for r in rows]

    def get_chunks(self, chunk_ids: Sequence[int]) -> list[dict[str, Any]]:
        if not chunk_ids:
            return []
        marks = ",".join("?" * len(chunk_ids))
        with self.connect() as conn:
            rows = conn.execute(
                f"""SELECT c.id AS chunk_id, c.document_id, d.filename, c.page_start, c.page_end,
                           c.chunk_index, c.text
                    FROM chunks c JOIN documents d ON d.id = c.document_id
                    WHERE c.id IN ({marks})""",
                list(chunk_ids),
            ).fetchall()
        return [dict(r) for r in rows]

    def count_indexed(self) -> int:
        with self.connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]

    # ----------------------------------------------------------------- messages
    @staticmethod
    def _message(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        raw = data.get("sources")
        data["sources"] = json.loads(raw) if raw else []
        return data

    def add_message(
        self,
        thread_id: str,
        role: str,
        content: str,
        *,
        sources: list[dict[str, Any]] | None = None,
        model: str | None = None,
        latency_ms: int | None = None,
    ) -> dict[str, Any]:
        with self.connect() as conn:
            cur = conn.execute(
                """INSERT INTO messages (thread_id, role, content, sources, model, latency_ms, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (thread_id, role, content, json.dumps(sources) if sources else None, model, latency_ms, utcnow()),
            )
            self._touch(conn, thread_id)
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)).fetchone()
        return self._message(row)

    def list_messages(self, thread_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM messages WHERE thread_id = ? ORDER BY id", (thread_id,)).fetchall()
        return [self._message(r) for r in rows]

    def recent_messages(self, thread_id: str, limit: int) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE thread_id = ? ORDER BY id DESC LIMIT ?", (thread_id, limit)
            ).fetchall()
        return [self._message(r) for r in reversed(rows)]
