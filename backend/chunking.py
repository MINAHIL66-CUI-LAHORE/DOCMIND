"""Page-aware, sentence-aware text chunking with overlap.

Chunks never cut a sentence in half (unless a single sentence is longer than the
chunk size) and remember which pages they came from, so answers can cite pages.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
_BULLET = re.compile(r"^\s*(?:[•◦▪●\-–*]|\d{1,3}[.)])\s+")


@dataclass
class Chunk:
    index: int
    page_start: int
    page_end: int
    text: str


@dataclass
class _Unit:
    text: str
    page: int
    new_paragraph: bool


def clean_page_text(raw: str) -> str:
    """Normalise text extracted from a PDF page.

    - NFKC folds ligatures (ﬁ -> fi) and odd spaces
    - re-joins words hyphenated across line breaks
    - turns hard-wrapped lines into paragraphs; blank lines and bullets start new ones
    """
    text = unicodedata.normalize("NFKC", raw).replace("\x00", "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    paragraphs: list[str] = []
    current: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        if _BULLET.match(stripped) and current:
            paragraphs.append(" ".join(current))
            current = []
        current.append(stripped)
    if current:
        paragraphs.append(" ".join(current))
    return "\n".join(paragraphs).strip()


def split_sentences(paragraph: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_END.split(paragraph)]
    return [p for p in parts if p]


def _hard_wrap(text: str, size: int) -> list[str]:
    """Break an over-long sentence on word boundaries."""
    pieces: list[str] = []
    words = text.split(" ")
    buf = ""
    for word in words:
        if buf and len(buf) + 1 + len(word) > size:
            pieces.append(buf)
            buf = word
        else:
            buf = f"{buf} {word}" if buf else word
    if buf:
        pieces.append(buf)
    return pieces


def _units(pages: list[str], size: int) -> list[_Unit]:
    units: list[_Unit] = []
    for page_no, page_text in enumerate(pages, start=1):
        for paragraph in page_text.split("\n"):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            first = True
            for sentence in split_sentences(paragraph):
                for piece in _hard_wrap(sentence, size) if len(sentence) > size else [sentence]:
                    units.append(_Unit(piece, page_no, first))
                    first = False
    return units


def _join(units: list[_Unit]) -> str:
    out: list[str] = []
    for i, unit in enumerate(units):
        if i:
            out.append("\n" if unit.new_paragraph else " ")
        out.append(unit.text)
    return "".join(out)


def _chunk_units(units: list[_Unit], chunk_size: int, overlap: int) -> list[tuple[int, int, str]]:
    """Group units into (page_start, page_end, text) chunks of about chunk_size characters."""
    out: list[tuple[int, int, str]] = []
    current: list[_Unit] = []
    length = 0
    fresh = 0  # units added since the last flush (carry-over doesn't count)

    def flush() -> None:
        text = _join(current).strip()
        if text:
            out.append((min(u.page for u in current), max(u.page for u in current), text))

    for unit in units:
        cost = len(unit.text) + 1
        if current and length + cost > chunk_size:
            flush()
            carry: list[_Unit] = []
            carried = 0
            for prev in reversed(current):
                if carried + len(prev.text) + 1 > overlap:
                    break
                carry.insert(0, prev)
                carried += len(prev.text) + 1
            current, length, fresh = carry, carried, 0
        current.append(unit)
        length += cost
        fresh += 1

    if current and fresh:
        flush()
    return out


def chunk_pages(
    pages: list[str], chunk_size: int = 1000, overlap: int = 150, cross_page: bool = False
) -> list[Chunk]:
    """Split page texts into overlapping chunks of roughly ``chunk_size`` characters.

    By default a chunk never crosses a page boundary, so every citation points at exactly one
    page. Set ``cross_page=True`` to let chunks run on across pages (page_start != page_end).
    """
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters")
    overlap = max(0, min(overlap, chunk_size // 2))

    units = _units(pages, chunk_size)
    if cross_page:
        groups = [units]
    else:
        by_page: dict[int, list[_Unit]] = {}
        for unit in units:
            by_page.setdefault(unit.page, []).append(unit)
        groups = [by_page[p] for p in sorted(by_page)]

    chunks: list[Chunk] = []
    for group in groups:
        for start, end, text in _chunk_units(group, chunk_size, overlap):
            chunks.append(Chunk(index=len(chunks), page_start=start, page_end=end, text=text))
    return chunks
