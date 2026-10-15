from backend.chunking import Chunk
from backend.retrieval import Retriever, build_fts_query, query_terms


def _doc(db, thread_id, name="a.pdf", sha="x", texts=("alpha beta", "gamma delta")):
    chunks = [Chunk(i, i + 1, i + 1, t) for i, t in enumerate(texts)]
    return db.add_document(
        thread_id, filename=name, sha256=sha, size_bytes=10, pages=list(texts), chunks=chunks
    )


def test_thread_lifecycle(db):
    t = db.create_thread()
    assert t["title"] == "New thread" and len(t["id"]) == 32
    db.rename_thread(t["id"], "  Renamed  ")
    assert db.get_thread(t["id"])["title"] == "Renamed"
    assert db.delete_thread(t["id"]) is True
    assert db.get_thread(t["id"]) is None


def test_messages_round_trip_with_sources(db):
    t = db.create_thread()
    db.add_message(t["id"], "user", "hi")
    src = [{"id": "S1", "document_id": "d", "filename": "a.pdf", "page_start": 1, "page_end": 1, "text": "x"}]
    db.add_message(t["id"], "assistant", "hello [S1]", sources=src, model="m", latency_ms=12)
    msgs = db.list_messages(t["id"])
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["sources"] == src and msgs[0]["sources"] == []
    assert [m["content"] for m in db.recent_messages(t["id"], 1)] == ["hello [S1]"]


def test_fts_index_follows_deletes(db):
    t = db.create_thread()
    doc = _doc(db, t["id"])
    r = Retriever(db)
    assert r.search(t["id"], "alpha")
    db.delete_document(t["id"], doc["id"])
    assert r.search(t["id"], "alpha") == []
    assert db.count_indexed() == 0


def test_deleting_thread_removes_everything(db):
    t = db.create_thread()
    _doc(db, t["id"])
    db.add_message(t["id"], "user", "q")
    db.delete_thread(t["id"])
    assert db.count_indexed() == 0
    with db.connect() as c:
        for table in ("documents", "pages", "chunks", "messages"):
            assert c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_search_is_scoped_to_thread(db):
    a, b = db.create_thread(), db.create_thread()
    _doc(db, a["id"], texts=("zebra crossing",))
    _doc(db, b["id"], texts=("zebra stripes",))
    hits = Retriever(db).search(a["id"], "zebra")
    assert len(hits) == 1 and "crossing" in hits[0].text


def test_query_building_is_safe_and_stems():
    assert build_fts_query("What is the refund policy?") == '"refund" OR "policy"'
    assert build_fts_query("the of and") is None
    assert build_fts_query('"; DROP TABLE x; --') is not None  # quoted, can't break FTS syntax
    assert query_terms("Refunds, refunds and REFUNDS!") == ["refunds"]  # lower-cased, de-duplicated


def test_porter_stemming_matches_plurals(db):
    t = db.create_thread()
    _doc(db, t["id"], texts=("Members receive discounts on parts",))
    assert Retriever(db).search(t["id"], "member discount")


def test_special_characters_do_not_crash_search(db):
    t = db.create_thread()
    _doc(db, t["id"])
    for q in ['")(*&^', "NEAR(a b)", "a AND OR", "''", "alpha:beta"]:
        Retriever(db).search(t["id"], q)
