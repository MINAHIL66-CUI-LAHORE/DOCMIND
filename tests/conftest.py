from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from backend.config import Settings  # noqa: E402
from backend.database import Database  # noqa: E402


@pytest.fixture()
def settings(tmp_path) -> Settings:
    return Settings(anthropic_api_key=None, data_dir=tmp_path / "data")


@pytest.fixture()
def db(settings) -> Database:
    return Database(settings.db_path)


@pytest.fixture()
def store(settings):
    """A real (embedded) Qdrant vector database in a temporary folder."""
    pytest.importorskip("qdrant_client")
    from backend.vectorstore import VectorStore

    return VectorStore(path=settings.qdrant_path)


@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory) -> bytes:
    pytest.importorskip("reportlab")
    from make_sample_pdf import build

    path = tmp_path_factory.mktemp("pdf") / "handbook.pdf"
    build(path)
    return path.read_bytes()
