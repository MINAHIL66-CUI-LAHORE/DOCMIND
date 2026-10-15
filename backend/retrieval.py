"""Passage retrieval: SQLite FTS5 keyword search (BM25) fused with Qdrant vector search."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .database import Database
from .embeddings import Embedder
from .vectorstore import VectorStore

STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be because been before being below between
    both but by can could did do does doing down during each few for from further had has have having he her here
    hers him his how i if in into is it its itself just me more most my no nor not now of off on once only or other
    our out over own same she should so some such than that the their them then there these they this those through
    to too under until up us very was we were what when where which while who whom why will with would you your
    please tell give show explain describe document documents pdf file text page pages""".split()
)

_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def query_terms(text: str) -> list[str]:
    """Lower-cased content words from free text (stopwords and 1-char tokens removed, order kept)."""
    seen: set[str] = set()
    terms: list[str] = []
    for word in _WORD.findall(text.lower()):
        if len(word) < 2 or word in STOPWORDS or word in seen:
            continue
        seen.add(word)
        terms.append(word)
    return terms


def build_fts_query(text: str) -> str | None:
    """Turn free text into a safe FTS5 query: every term quoted, joined with OR."""
    terms = query_terms(text)
    if not terms:
        return None
    return " OR ".join('"' + t.replace('"', "") + '"' for t in terms[:24])


@dataclass
class Hit:
    chunk_id: int
    document_id: str
    filename: str
    page_start: int
    page_end: int
    text: str
    score: float


RRF_K = 60  # reciprocal-rank-fusion constant; 60 is the standard default
MIN_SIMILARITY = 0.2  # ignore vector matches that are barely related to the question


def fuse(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: merge several best-first lists of ids into one list of (id, score)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class Retriever:
    """Keyword (BM25) search, plus meaning-based search in Qdrant when an embedder is given; results are fused."""

    def __init__(self, db: Database, embedder: Embedder | None = None, store: VectorStore | None = None):
        self.db = db
        self.embedder = embedder
        self.store = store

    def _vector_ids(self, thread_id: str, query: str, limit: int, document_id: str | None) -> list[int]:
        if not (self.embedder and self.store):
            return []
        try:
            matches = self.store.query(
                self.embedder.embed_query(query),
                thread_id=thread_id,
                model=self.embedder.name,
                limit=limit,
                document_id=document_id,
            )
        except Exception:  # never let a vector problem break keyword search
            return []
        return [cid for cid, similarity in matches if similarity >= MIN_SIMILARITY]

    def search(self, thread_id: str, query: str, top_k: int = 6, document_id: str | None = None) -> list[Hit]:
        top_k = max(1, min(top_k, 12))
        pool = top_k * 3  # candidates taken from each method before fusing
        fts = build_fts_query(query)
        keyword_rows = (
            self.db.search_chunks(thread_id, fts, limit=pool, document_id=document_id) if fts else []
        )
        vector_ids = self._vector_ids(thread_id, query, pool, document_id)

        if not vector_ids:  # keyword-only: same behaviour as before
            return [
                Hit(
                    chunk_id=r["chunk_id"],
                    document_id=r["document_id"],
                    filename=r["filename"],
                    page_start=r["page_start"],
                    page_end=r["page_end"],
                    text=r["text"],
                    score=round(-float(r["rank"]), 4),  # bm25() is lower-is-better and negative
                )
                for r in keyword_rows[:top_k]
            ]

        fused = fuse([[r["chunk_id"] for r in keyword_rows], vector_ids])[:top_k]
        rows = {r["chunk_id"]: r for r in keyword_rows}
        missing = [cid for cid, _ in fused if cid not in rows]
        rows.update({r["chunk_id"]: r for r in self.db.get_chunks(missing)})
        return [
            Hit(
                chunk_id=cid,
                document_id=rows[cid]["document_id"],
                filename=rows[cid]["filename"],
                page_start=rows[cid]["page_start"],
                page_end=rows[cid]["page_end"],
                text=rows[cid]["text"],
                score=round(score, 4),
            )
            for cid, score in fused
            if cid in rows
        ]
