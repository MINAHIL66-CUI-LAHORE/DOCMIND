"""PDF -> pages -> chunks -> database."""

from __future__ import annotations

import hashlib
import io
import logging
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .chunking import chunk_pages, clean_page_text
from .config import Settings
from .database import Database
from .embeddings import get_embedder
from .vectorstore import get_vectorstore

log = logging.getLogger("docmind.ingestion")


class IngestionError(Exception):
    """The file can't be turned into searchable text (message is shown to the user)."""


class DuplicateDocument(IngestionError):
    """The same file was already added to this thread."""


def extract_pages(data: bytes, max_pages: int) -> list[str]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                if not reader.decrypt(""):
                    raise IngestionError("This PDF is password-protected. Remove the password and upload it again.")
            except IngestionError:
                raise
            except Exception as exc:  # pragma: no cover - depends on crypto backend
                raise IngestionError("This PDF is encrypted and couldn't be opened.") from exc
        total = len(reader.pages)
    except IngestionError:
        raise
    except (PdfReadError, ValueError, OSError, KeyError, TypeError) as exc:
        raise IngestionError("This file couldn't be read as a PDF. It may be damaged.") from exc

    if total == 0:
        raise IngestionError("This PDF has no pages.")
    if total > max_pages:
        raise IngestionError(f"This PDF has {total} pages; the limit is {max_pages}.")

    pages: list[str] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            pages.append(clean_page_text(page.extract_text() or ""))
        except Exception:  # a single bad page shouldn't sink the whole document
            log.warning("could not extract text from page %s", index, exc_info=True)
            pages.append("")
    return pages


def ingest_pdf(db: Database, settings: Settings, thread_id: str, filename: str, data: bytes) -> dict[str, Any]:
    if not data.lstrip()[:5] == b"%PDF-" and b"%PDF-" not in data[:1024]:
        raise IngestionError("That file isn't a PDF.")

    digest = hashlib.sha256(data).hexdigest()
    if db.find_document_by_hash(thread_id, digest):
        raise DuplicateDocument(f"“{filename}” is already in this thread.")

    pages = extract_pages(data, settings.max_pages)
    if not any(pages):
        raise IngestionError(
            "No selectable text was found. This looks like a scanned PDF; run it through OCR first, then upload it again."
        )

    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    log.info("ingested %s: %d pages -> %d chunks", filename, len(pages), len(chunks))
    doc = db.add_document(
        thread_id,
        filename=filename,
        sha256=digest,
        size_bytes=len(data),
        pages=pages,
        chunks=chunks,
    )
    _index_vectors(db, settings, thread_id, doc, [c.text for c in chunks], filename)
    return doc


def _index_vectors(db: Database, settings: Settings, thread_id: str, doc: dict[str, Any], texts: list[str], filename: str) -> None:
    """Embed the passages and store the vectors in Qdrant. Keyword search works even if this fails."""
    embedder = get_embedder(settings)
    store = get_vectorstore(settings) if embedder else None
    if not (embedder and store and texts):
        return
    try:
        vectors = embedder.embed_passages(texts)
        chunk_ids = db.chunk_ids_for_document(doc["id"])
        if len(chunk_ids) != len(vectors):
            raise RuntimeError("chunk/vector count mismatch")
        store.add(chunk_ids, vectors, thread_id=thread_id, document_id=doc["id"], model=embedder.name)
    except Exception:  # keyword search still works without vectors
        log.warning("embedding %s failed; it will be searchable by keywords only", filename, exc_info=True)
