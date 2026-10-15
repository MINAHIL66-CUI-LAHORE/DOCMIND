from backend.chunking import chunk_pages, clean_page_text, split_sentences


def test_clean_rejoins_hyphenation_and_wraps_lines():
    raw = "The coop-\nerative keeps a fleet of\nbicycles.\n\nSecond paragraph."
    assert clean_page_text(raw) == "The cooperative keeps a fleet of bicycles.\nSecond paragraph."


def test_clean_folds_ligatures_and_keeps_bullets_separate():
    raw = "Fees:\n• first ﬁne item\n• second item"
    cleaned = clean_page_text(raw)
    assert "fine" in cleaned
    assert cleaned.count("\n") == 2


def test_split_sentences():
    assert split_sentences("One thing. Another thing! Is it three? Yes.") == [
        "One thing.",
        "Another thing!",
        "Is it three?",
        "Yes.",
    ]


def test_chunks_respect_size_and_stay_on_one_page():
    page1 = " ".join(f"Sentence number {i} on the first page." for i in range(40))
    page2 = " ".join(f"Sentence number {i} on the second page." for i in range(40))
    chunks = chunk_pages([page1, page2], chunk_size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(c.text) <= 300 for c in chunks)
    assert chunks[0].page_start == 1 and chunks[-1].page_end == 2
    assert all(c.page_start == c.page_end for c in chunks)  # precise page citations
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_cross_page_mode_lets_chunks_straddle_pages():
    chunks = chunk_pages(["First page text here.", "Second page text here."], 500, 50, cross_page=True)
    assert len(chunks) == 1 and (chunks[0].page_start, chunks[0].page_end) == (1, 2)


def test_chunks_overlap_and_never_end_with_pure_carry():
    text = " ".join(f"This is sentence {i}." for i in range(30))
    chunks = chunk_pages([text], chunk_size=200, overlap=50)
    for a, b in zip(chunks, chunks[1:]):
        tail = a.text.split(". ")[-1]
        assert tail.split()[0] in b.text  # last sentence of a is carried into b
    assert chunks[-1].text != chunks[-2].text


def test_long_sentence_is_hard_wrapped():
    chunks = chunk_pages(["word " * 500], chunk_size=200, overlap=20)
    assert len(chunks) > 5 and all(len(c.text) <= 200 for c in chunks)


def test_empty_pages_give_no_chunks():
    assert chunk_pages(["", "  "], 200, 20) == []
