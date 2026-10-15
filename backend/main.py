"""FastAPI application.

Run with:  uvicorn backend.main:create_app --factory
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Iterator

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse

from . import __version__
from .agent import Agent, build_agent
from .config import Settings
from .database import Database
from .ingestion import DuplicateDocument, IngestionError, ingest_pdf
from .embeddings import get_embedder
from .vectorstore import get_vectorstore
from .retrieval import Retriever
from .schemas import (
    ChatRequest,
    ChatResponse,
    DocumentOut,
    Health,
    MessageOut,
    SearchHit,
    ThreadCreate,
    ThreadDetail,
    ThreadOut,
    ThreadUpdate,
)
from .service import ChatError, ChatService, maybe_autotitle, title_from_filename

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def safe_filename(name: str | None) -> str:
    base = Path((name or "document.pdf").replace("\\", "/")).name.strip()
    base = re.sub(r"[\x00-\x1f]", "", base)[:180]
    return base or "document.pdf"


def create_app(settings: Settings | None = None, agent: Agent | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    db = Database(settings.db_path)
    agent = agent or build_agent(db, settings)
    chat = ChatService(db, agent, settings)
    store = get_vectorstore(settings)
    retriever = Retriever(db, get_embedder(settings), store)

    app = FastAPI(
        title="DocMind API",
        version=__version__,
        description="Upload PDFs into a thread, then chat with an agent that retrieves from them.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def require_thread(thread_id: str) -> dict[str, Any]:
        thread = db.get_thread(thread_id)
        if not thread:
            raise HTTPException(404, "Thread not found.")
        return thread

    # ------------------------------------------------------------------ health
    @app.get("/health", response_model=Health, tags=["system"])
    def health() -> Health:
        live = bool(getattr(agent, "live", False))
        return Health(
            status="ok",
            agent=getattr(agent, "provider", "extractive"),
            model=agent.label,
            live_model=live,
            version=__version__,
        )

    # ----------------------------------------------------------------- threads
    @app.post("/threads", response_model=ThreadOut, status_code=201, tags=["threads"])
    def create_thread(body: ThreadCreate | None = None) -> dict[str, Any]:
        """Create a thread. The returned ``id`` is the ``thread_id`` used by every other endpoint."""
        return db.create_thread(body.title if body else None)

    @app.get("/threads", response_model=list[ThreadOut], tags=["threads"])
    def list_threads() -> list[dict[str, Any]]:
        return db.list_threads()

    @app.get("/threads/{thread_id}", response_model=ThreadDetail, tags=["threads"])
    def get_thread(thread_id: str) -> dict[str, Any]:
        thread = require_thread(thread_id)
        return {**thread, "documents": db.list_documents(thread_id)}

    @app.patch("/threads/{thread_id}", response_model=ThreadOut, tags=["threads"])
    def rename_thread(thread_id: str, body: ThreadUpdate) -> dict[str, Any]:
        require_thread(thread_id)
        db.rename_thread(thread_id, body.title)
        return db.get_thread(thread_id)  # type: ignore[return-value]

    @app.delete("/threads/{thread_id}", status_code=204, tags=["threads"])
    def delete_thread(thread_id: str) -> None:
        if not db.delete_thread(thread_id):
            raise HTTPException(404, "Thread not found.")
        if store:
            store.delete_thread(thread_id)

    # --------------------------------------------------------------- documents
    @app.post("/threads/{thread_id}/documents", response_model=DocumentOut, status_code=201, tags=["documents"])
    def upload_document(thread_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
        """Upload a PDF: extract its text, split it into passages and index them for retrieval."""
        require_thread(thread_id)
        data = bytearray()
        while block := file.file.read(1024 * 1024):
            data.extend(block)
            if len(data) > settings.max_upload_bytes:
                raise HTTPException(413, f"That file is larger than the {settings.max_upload_mb} MB limit.")
        if not data:
            raise HTTPException(422, "That file is empty.")
        name = safe_filename(file.filename)
        try:
            doc = ingest_pdf(db, settings, thread_id, name, bytes(data))
        except DuplicateDocument as exc:
            raise HTTPException(409, str(exc)) from exc
        except IngestionError as exc:
            raise HTTPException(422, str(exc)) from exc
        maybe_autotitle(db, thread_id, title_from_filename(name))
        return doc

    @app.get("/threads/{thread_id}/documents", response_model=list[DocumentOut], tags=["documents"])
    def list_documents(thread_id: str) -> list[dict[str, Any]]:
        require_thread(thread_id)
        return db.list_documents(thread_id)

    @app.delete("/threads/{thread_id}/documents/{document_id}", status_code=204, tags=["documents"])
    def delete_document(thread_id: str, document_id: str) -> None:
        require_thread(thread_id)
        if not db.delete_document(thread_id, document_id):
            raise HTTPException(404, "Document not found.")
        if store:
            store.delete_document(document_id)

    @app.get("/threads/{thread_id}/search", response_model=list[SearchHit], tags=["documents"])
    def search(thread_id: str, q: str, k: int = 6) -> list[SearchHit]:
        """Run the retriever directly (useful for debugging what the agent can see)."""
        require_thread(thread_id)
        return [
            SearchHit(filename=h.filename, page_start=h.page_start, page_end=h.page_end, score=h.score, text=h.text)
            for h in retriever.search(thread_id, q, k)
        ]

    # ---------------------------------------------------------------- messages
    @app.get("/threads/{thread_id}/messages", response_model=list[MessageOut], tags=["chat"])
    def list_messages(thread_id: str) -> list[dict[str, Any]]:
        require_thread(thread_id)
        return db.list_messages(thread_id)

    @app.post("/threads/{thread_id}/chat", response_model=ChatResponse, tags=["chat"])
    def send_message(thread_id: str, body: ChatRequest) -> ChatResponse:
        """Ask a question. Both the question and the agent's answer are stored in the thread."""
        require_thread(thread_id)
        text = body.message.strip()
        if not text:
            raise HTTPException(422, "Message is empty.")
        try:
            user_msg, assistant_msg = chat.reply(thread_id, text)
        except ChatError as exc:
            raise HTTPException(502, str(exc)) from exc
        return ChatResponse(user_message=user_msg, assistant_message=assistant_msg)

    @app.post("/threads/{thread_id}/chat/stream", tags=["chat"])
    def stream_message(thread_id: str, body: ChatRequest) -> StreamingResponse:
        """Same as /chat but streamed as server-sent events (status, delta, retrieved, done, error)."""
        require_thread(thread_id)
        text = body.message.strip()
        if not text:
            raise HTTPException(422, "Message is empty.")

        def events() -> Iterator[str]:
            for event in chat.stream_reply(thread_id, text):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/threads/{thread_id}/export", response_class=PlainTextResponse, tags=["chat"])
    def export_thread(thread_id: str) -> PlainTextResponse:
        """The whole conversation as Markdown, with sources."""
        thread = require_thread(thread_id)
        lines = [f"# {thread['title']}", ""]
        docs = db.list_documents(thread_id)
        if docs:
            lines += ["Documents: " + ", ".join(d["filename"] for d in docs), ""]
        for msg in db.list_messages(thread_id):
            lines += [f"### {'You' if msg['role'] == 'user' else 'DocMind'}", "", msg["content"], ""]
            for src in msg["sources"]:
                pages = src["page_start"] if src["page_start"] == src["page_end"] else f"{src['page_start']}-{src['page_end']}"
                lines.append(f"> [{src['id']}] {src['filename']}, p. {pages}")
            if msg["sources"]:
                lines.append("")
        filename = re.sub(r"[^\w\-]+", "_", thread["title"]).strip("_") or "thread"
        return PlainTextResponse(
            "\n".join(lines),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}.md"'},
        )

    return app
