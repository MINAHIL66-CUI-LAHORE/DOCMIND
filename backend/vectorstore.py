"""Vector database (Qdrant) for passage embeddings.

SQLite keeps the relational data (threads, documents, pages, chunks, messages) and the keyword index.
Qdrant keeps one embedding per chunk and answers "which passages mean something similar to this question?".
The Qdrant point id is the SQLite ``chunks.id``, so the two stores always agree about which passage is which.

Every point carries ``thread_id`` and ``document_id`` in its payload, so a search is always filtered to one
thread (and optionally one document). Each embedding model gets its own collection, so vectors from different
models are never mixed.

Two ways to run it (see ``Settings``):
  * ``QDRANT_URL`` set      -> talk to a Qdrant server (what docker-compose does)
  * ``QDRANT_URL`` not set  -> embedded Qdrant stored in ``data/qdrant`` (no server needed; used for development and tests)

If ``qdrant-client`` isn't installed or the server can't be reached, DocMind logs a warning and keeps working
with keyword search.
"""

from __future__ import annotations

import logging
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Sequence

from .config import Settings

log = logging.getLogger("docmind.vectorstore")

PREFIX = "docmind_"


def collection_name(model: str) -> str:
    """One collection per embedding model, with a name Qdrant accepts."""
    return PREFIX + (re.sub(r"[^A-Za-z0-9_-]+", "_", model).strip("_") or "default")


class VectorStore:
    def __init__(self, url: str = "", api_key: str | None = None, path: Path | str | None = None):
        from qdrant_client import QdrantClient  # imported lazily so the app still starts without it

        if url:
            self._client = QdrantClient(url=url, api_key=api_key or None, timeout=30)
            self.server = True
            self.where = url
            for attempt in range(10):  # the server may still be starting (docker-compose starts both together)
                try:
                    self._client.get_collections()
                    break
                except Exception:
                    if attempt == 9:
                        raise
                    time.sleep(1.5)
        else:
            p = Path(path or "data/qdrant")
            p.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(p))
            self.server = False
            self.where = str(p)

    # ------------------------------------------------------------------ helpers
    def _models(self):
        from qdrant_client import models

        return models

    def _filter(self, *, thread_id: str | None = None, document_id: str | None = None):
        m = self._models()
        must = []
        if thread_id:
            must.append(m.FieldCondition(key="thread_id", match=m.MatchValue(value=thread_id)))
        if document_id:
            must.append(m.FieldCondition(key="document_id", match=m.MatchValue(value=document_id)))
        return m.Filter(must=must)

    def _names(self) -> list[str]:
        return [c.name for c in self._client.get_collections().collections if c.name.startswith(PREFIX)]

    def _ensure(self, name: str, size: int) -> None:
        m = self._models()
        if self._client.collection_exists(name):
            return
        self._client.create_collection(
            collection_name=name, vectors_config=m.VectorParams(size=size, distance=m.Distance.COSINE)
        )
        if not self.server:  # embedded mode ignores payload indexes
            return
        for field in ("thread_id", "document_id"):  # makes the per-thread filter fast on a server
            self._client.create_payload_index(name, field_name=field, field_schema=m.PayloadSchemaType.KEYWORD)

    # --------------------------------------------------------------------- API
    def add(
        self,
        chunk_ids: Sequence[int],
        vectors: Sequence[Sequence[float]],
        *,
        thread_id: str,
        document_id: str,
        model: str,
    ) -> None:
        if not chunk_ids:
            return
        m = self._models()
        name = collection_name(model)
        self._ensure(name, len(vectors[0]))
        points = [
            m.PointStruct(
                id=int(cid),
                vector=[float(x) for x in vec],
                payload={"thread_id": thread_id, "document_id": document_id, "model": model},
            )
            for cid, vec in zip(chunk_ids, vectors)
        ]
        step = 256  # keep each write small
        for i in range(0, len(points), step):
            self._client.upsert(collection_name=name, points=points[i : i + step], wait=True)

    def query(
        self,
        vector: Sequence[float],
        *,
        thread_id: str,
        model: str,
        limit: int,
        document_id: str | None = None,
    ) -> list[tuple[int, float]]:
        """(chunk_id, cosine similarity) for the closest passages of one thread, best first."""
        name = collection_name(model)
        if not self._client.collection_exists(name):
            return []
        res = self._client.query_points(
            collection_name=name,
            query=[float(x) for x in vector],
            query_filter=self._filter(thread_id=thread_id, document_id=document_id),
            limit=max(1, limit),
            with_payload=False,
        )
        return [(int(p.id), float(p.score)) for p in res.points]

    def _delete(self, flt) -> None:
        m = self._models()
        for name in self._names():
            self._client.delete(collection_name=name, points_selector=m.FilterSelector(filter=flt), wait=True)

    def delete_document(self, document_id: str) -> None:
        self._delete(self._filter(document_id=document_id))

    def delete_thread(self, thread_id: str) -> None:
        self._delete(self._filter(thread_id=thread_id))

    def close(self) -> None:
        """Release the connection (embedded Qdrant allows only one open copy of its folder)."""
        self._client.close()

    def count(self) -> int:
        return sum(self._client.count(collection_name=n, exact=True).count for n in self._names())


@lru_cache(maxsize=4)
def _load(url: str, api_key: str, path: str) -> VectorStore | None:
    try:
        store = VectorStore(url=url, api_key=api_key or None, path=path)
        log.info("vector database ready: Qdrant at %s (%d vectors)", store.where, store.count())
        return store
    except ImportError:
        log.warning("qdrant-client is not installed, using keyword search only (pip install qdrant-client)")
    except Exception as exc:  # server down, corrupt folder, permissions, ...
        log.warning("could not open Qdrant (%s), using keyword search only", exc)
    return None


def get_vectorstore(settings: Settings) -> VectorStore | None:
    """The Qdrant store for these settings, or None when embeddings are off and no store exists yet."""
    if not settings.embedding_model and not settings.qdrant_url and not settings.qdrant_path.exists():
        return None
    return _load(settings.qdrant_url, settings.qdrant_api_key or "", str(settings.qdrant_path))
