"""End-to-end API tests using the offline (extractive) agent."""

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app


@pytest.fixture()
def client(settings):
    return TestClient(create_app(settings))


def upload(client, thread_id, data, name="handbook.pdf"):
    return client.post(f"/threads/{thread_id}/documents", files={"file": (name, data, "application/pdf")})


def test_health_reports_offline_agent(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["live_model"] is False and body["agent"] == "extractive"


def test_full_flow_thread_upload_chat_history(client, sample_pdf):
    # 1. create a thread -> thread_id
    thread = client.post("/threads").json()
    tid = thread["id"]
    assert thread["title"] == "New thread"

    # 2. upload + ingest
    res = upload(client, tid, sample_pdf)
    assert res.status_code == 201, res.text
    doc = res.json()
    assert doc["page_count"] == 5 and doc["chunk_count"] == 5  # one passage per short page
    assert client.get(f"/threads/{tid}").json()["title"] == "handbook"  # auto-titled from the file

    # 3. ask a question; answer cites the right page
    res = client.post(f"/threads/{tid}/chat", json={"message": "How much does a student membership cost?"})
    assert res.status_code == 200, res.text
    answer = res.json()["assistant_message"]
    assert answer["sources"], "expected cited sources"
    assert answer["sources"][0]["page_start"] == 2
    assert "25 dollars" in answer["sources"][0]["text"]

    # 4. both turns are stored, in order
    msgs = client.get(f"/threads/{tid}/messages").json()
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[0]["content"].startswith("How much")

    # 5. thread list shows counts
    row = next(t for t in client.get("/threads").json() if t["id"] == tid)
    assert row["document_count"] == 1 and row["message_count"] == 2


def test_stream_endpoint_emits_events_and_persists(client, sample_pdf):
    tid = client.post("/threads").json()["id"]
    upload(client, tid, sample_pdf)
    with client.stream("POST", f"/threads/{tid}/chat/stream", json={"message": "opening hours workshop"}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        lines = [ln for ln in r.iter_lines() if ln.startswith("data: ")]
    import json

    events = [json.loads(ln[6:]) for ln in lines]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "user_message" and kinds[-1] == "done"
    assert "delta" in kinds and "retrieved" in kinds
    assert len(client.get(f"/threads/{tid}/messages").json()) == 2


def test_chat_without_documents_is_polite(client):
    tid = client.post("/threads").json()["id"]
    res = client.post(f"/threads/{tid}/chat", json={"message": "hello?"})
    assert res.status_code == 200
    assert "Upload a PDF" in res.json()["assistant_message"]["content"]


def test_upload_validation(client, sample_pdf):
    tid = client.post("/threads").json()["id"]
    assert upload(client, tid, b"not a pdf at all", "x.pdf").status_code == 422
    assert upload(client, tid, b"", "x.pdf").status_code == 422
    assert upload(client, tid, b"%PDF-1.4 garbage garbage", "bad.pdf").status_code == 422
    assert upload(client, tid, sample_pdf).status_code == 201
    dup = upload(client, tid, sample_pdf, "copy.pdf")
    assert dup.status_code == 409 and "already" in dup.json()["detail"]
    assert upload(client, "nope", sample_pdf).status_code == 404


def test_upload_size_limit(settings, sample_pdf):
    from dataclasses import replace

    client = TestClient(create_app(replace(settings, max_upload_mb=0)))
    tid = client.post("/threads").json()["id"]
    assert upload(client, tid, sample_pdf).status_code == 413


def test_scanned_pdf_gets_a_helpful_error(client):
    from pypdf import PdfWriter
    import io

    w = PdfWriter()
    w.add_blank_page(200, 200)
    buf = io.BytesIO()
    w.write(buf)
    tid = client.post("/threads").json()["id"]
    res = upload(client, tid, buf.getvalue(), "scan.pdf")
    assert res.status_code == 422 and "OCR" in res.json()["detail"]


def test_rename_delete_and_export(client, sample_pdf):
    tid = client.post("/threads", json={"title": "Coop questions"}).json()["id"]
    upload(client, tid, sample_pdf)
    client.post(f"/threads/{tid}/chat", json={"message": "loan bikes deposit cargo"})

    assert client.patch(f"/threads/{tid}", json={"title": "Renamed"}).json()["title"] == "Renamed"
    md = client.get(f"/threads/{tid}/export")
    assert md.status_code == 200 and md.text.startswith("# Renamed") and "### You" in md.text and "p. " in md.text
    assert "Renamed.md" in md.headers["content-disposition"]

    doc_id = client.get(f"/threads/{tid}/documents").json()[0]["id"]
    assert client.delete(f"/threads/{tid}/documents/{doc_id}").status_code == 204
    assert client.get(f"/threads/{tid}/search", params={"q": "deposit"}).json() == []

    assert client.delete(f"/threads/{tid}").status_code == 204
    assert client.get(f"/threads/{tid}").status_code == 404
    assert client.get(f"/threads/{tid}/messages").status_code == 404


def test_threads_are_isolated(client, sample_pdf):
    a = client.post("/threads").json()["id"]
    b = client.post("/threads").json()["id"]
    upload(client, a, sample_pdf)
    assert client.get(f"/threads/{b}/search", params={"q": "membership"}).json() == []
    assert client.get(f"/threads/{a}/search", params={"q": "membership"}).json()


def test_empty_message_rejected(client):
    tid = client.post("/threads").json()["id"]
    assert client.post(f"/threads/{tid}/chat", json={"message": ""}).status_code == 422
    assert client.post(f"/threads/{tid}/chat", json={"message": "   "}).status_code == 422


def test_deleting_document_and_thread_removes_their_vectors(settings, sample_pdf, monkeypatch):
    """With embeddings on, vectors go into Qdrant on upload and out again on delete."""
    from dataclasses import replace
    from tests.test_hybrid_search import FakeEmbedder
    from backend.vectorstore import get_vectorstore

    pytest.importorskip("qdrant_client")
    settings = replace(settings, embedding_model="fake-model")
    monkeypatch.setattr("backend.ingestion.get_embedder", lambda s: FakeEmbedder())
    client = TestClient(create_app(settings))
    store = get_vectorstore(settings)
    assert store is not None

    tid = client.post("/threads").json()["id"]
    doc = upload(client, tid, sample_pdf).json()
    assert store.count() == doc["chunk_count"] > 0

    assert client.delete(f"/threads/{tid}/documents/{doc['id']}").status_code == 204
    assert store.count() == 0

    doc = upload(client, tid, sample_pdf).json()
    assert store.count() == doc["chunk_count"]
    assert client.delete(f"/threads/{tid}").status_code == 204
    assert store.count() == 0
