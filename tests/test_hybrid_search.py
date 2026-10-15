"""Hybrid retrieval: SQLite keyword search + Qdrant vector search, with a tiny fake embedder (no model download)."""

import re
from dataclasses import replace

import backend.embeddings as emb
from backend.chunking import Chunk
from backend.ingestion import ingest_pdf
from backend.retrieval import Retriever, fuse

# words that mean the same thing share a dimension, like a real embedding model would
CONCEPTS = [{"refund", "reimbursement", "back"}, {"bike", "bicycle", "cycle"}, {"fee", "price", "cost", "dues"}]


class FakeEmbedder:
    name = "fake-model"

    def _vec(self, text):
        words = set(re.findall(r"[a-z]+", text.lower()))
        return [float(len(words & group)) for group in CONCEPTS] + [0.01]

    def embed_passages(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def _doc(db, thread_id, texts, embedder=None, sha="h", store=None):
    chunks = [Chunk(i, i + 1, i + 1, t) for i, t in enumerate(texts)]
    doc = db.add_document(thread_id, filename="a.pdf", sha256=sha, size_bytes=1, pages=list(texts), chunks=chunks)
    if embedder and store:
        store.add(
            db.chunk_ids_for_document(doc["id"]), embedder.embed_passages(texts),
            thread_id=thread_id, document_id=doc["id"], model=embedder.name,
        )
    return doc


TEXTS = ("Reimbursement is issued within ten days.", "Our bicycle workshop opens on Saturdays.", "Welcome to the co-op.")


def test_embeddings_find_a_passage_with_no_shared_words(db, store):
    t = db.create_thread()
    _doc(db, t["id"], TEXTS, FakeEmbedder(), store=store)
    question = "how do I get my money back"  # no keyword overlap with "Reimbursement"
    assert Retriever(db).search(t["id"], question) == []  # keyword-only misses it
    hits = Retriever(db, FakeEmbedder(), store).search(t["id"], "refund back")
    assert hits and "Reimbursement" in hits[0].text


def test_hybrid_keeps_exact_keyword_matches(db, store):
    t = db.create_thread()
    _doc(db, t["id"], TEXTS + ("Locker code 4471 is for staff.",), FakeEmbedder(), store=store)
    hits = Retriever(db, FakeEmbedder(), store).search(t["id"], "4471")
    assert hits and "4471" in hits[0].text


def test_without_vectors_it_behaves_like_keyword_search(db, store):
    t = db.create_thread()
    _doc(db, t["id"], TEXTS)  # stored with no embeddings
    hits = Retriever(db, FakeEmbedder(), store).search(t["id"], "workshop Saturdays")
    assert len(hits) == 1 and "workshop" in hits[0].text


def test_vectors_are_scoped_to_thread_and_deleted_with_document(db, store):
    a, b = db.create_thread(), db.create_thread()
    doc = _doc(db, a["id"], TEXTS, FakeEmbedder(), store=store)
    _doc(db, b["id"], ("Unrelated text here.",), FakeEmbedder(), sha="other", store=store)
    r = Retriever(db, FakeEmbedder(), store)
    assert all(h.document_id == doc["id"] for h in r.search(a["id"], "refund"))
    assert r.search(b["id"], "refund") == []
    assert store.count() == len(TEXTS) + 1
    db.delete_document(a["id"], doc["id"])
    store.delete_document(doc["id"])
    assert store.count() == 1


def test_vectors_from_another_model_are_ignored(db, store):
    t = db.create_thread()
    _doc(db, t["id"], TEXTS, FakeEmbedder(), store=store)
    other = FakeEmbedder()
    other.name = "different-model"
    assert Retriever(db, other, store).search(t["id"], "refund back") == []


def test_fuse_rewards_agreement():
    ranked = fuse([[1, 2, 3], [3, 4, 1]])
    assert [i for i, _ in ranked][:2] == [1, 3]  # found by both lists
    assert dict(ranked)[1] > dict(ranked)[4]


def test_ingest_stores_vectors_in_qdrant_and_survives_embedder_failure(db, settings, sample_pdf, store, monkeypatch):
    t = db.create_thread()
    settings = replace(settings, embedding_model="fake-model")
    monkeypatch.setattr("backend.ingestion.get_embedder", lambda s: FakeEmbedder())
    monkeypatch.setattr("backend.ingestion.get_vectorstore", lambda s: store)
    doc = ingest_pdf(db, settings, t["id"], "h.pdf", sample_pdf)
    assert store.count() == doc["chunk_count"]  # one vector per passage

    class Broken(FakeEmbedder):
        def embed_passages(self, texts):
            raise RuntimeError("boom")

    t2 = db.create_thread()
    monkeypatch.setattr("backend.ingestion.get_embedder", lambda s: Broken())
    doc2 = ingest_pdf(db, settings, t2["id"], "h.pdf", sample_pdf)
    assert doc2["chunk_count"] > 0 and Retriever(db).search(t2["id"], "membership")
    assert store.count() == doc["chunk_count"]  # nothing half-written


def test_vector_store_failure_falls_back_to_keywords(db, store):
    t = db.create_thread()
    _doc(db, t["id"], TEXTS, FakeEmbedder(), store=store)

    class BrokenStore:
        def query(self, *a, **k):
            raise RuntimeError("qdrant is down")

    hits = Retriever(db, FakeEmbedder(), BrokenStore()).search(t["id"], "workshop Saturdays")
    assert len(hits) == 1 and "workshop" in hits[0].text


def test_vectors_persist_on_disk(db, store, settings):
    from backend.vectorstore import VectorStore

    t = db.create_thread()
    _doc(db, t["id"], TEXTS, FakeEmbedder(), store=store)
    store.close()
    reopened = VectorStore(path=settings.qdrant_path)  # a new client on the same folder, like a restart
    assert reopened.count() == len(TEXTS)
    reopened.close()


def test_missing_fastembed_means_keyword_only(settings, monkeypatch):
    emb._load.cache_clear()
    monkeypatch.setitem(__import__("sys").modules, "fastembed", None)  # makes the import fail
    assert emb.get_embedder(replace(settings, embedding_model="some-model")) is None
    assert emb.get_embedder(settings) is None  # disabled by default
    emb._load.cache_clear()
