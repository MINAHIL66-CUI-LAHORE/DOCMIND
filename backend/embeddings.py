"""Optional text embeddings for meaning-based search.

DocMind always has keyword search (SQLite FTS5 + BM25). When an embedding model is available it also
stores one vector per passage and fuses both rankings (see ``retrieval.py``). If the model can't be
loaded (package missing, no internet for the first download) everything keeps working with keyword
search only.

Models run locally through ``fastembed`` (ONNX, no PyTorch, free, private). The default is multilingual,
so English and Urdu documents both work.
"""

from __future__ import annotations

import logging
from array import array
from functools import lru_cache
from typing import Protocol, Sequence

from .config import Settings

log = logging.getLogger("docmind.embeddings")


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    """Wraps fastembed. The model is downloaded on first use and cached on disk."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding  # imported lazily: it's an optional dependency

        self.name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


@lru_cache(maxsize=4)
def _load(model_name: str) -> Embedder | None:
    try:
        embedder = FastEmbedder(model_name)
        log.info("embeddings enabled: %s", model_name)
        return embedder
    except ImportError:
        log.warning("fastembed is not installed, using keyword search only (pip install fastembed)")
    except Exception as exc:  # download failed, unsupported model name, ...
        log.warning("could not load embedding model %s (%s), using keyword search only", model_name, exc)
    return None


def get_embedder(settings: Settings) -> Embedder | None:
    """The embedder for these settings, or None when embeddings are off or unavailable."""
    return _load(settings.embedding_model) if settings.embedding_model else None


# --------------------------------------------------------------------------- storage helpers
def pack(vector: Sequence[float]) -> bytes:
    """float32 bytes, the format stored in the database."""
    return array("f", vector).tobytes()


def unpack(blob: bytes) -> array:
    out = array("f")
    out.frombytes(blob)
    return out
