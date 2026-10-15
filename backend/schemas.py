"""Request and response models for the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ThreadCreate(BaseModel):
    title: str | None = Field(default=None, max_length=120)


class ThreadUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class DocumentOut(BaseModel):
    id: str
    thread_id: str
    filename: str
    size_bytes: int
    page_count: int
    chunk_count: int
    char_count: int
    created_at: str


class ThreadOut(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    document_count: int
    message_count: int


class ThreadDetail(ThreadOut):
    documents: list[DocumentOut]


class SourceOut(BaseModel):
    id: str
    document_id: str
    filename: str
    page_start: int
    page_end: int
    text: str
    score: float | None = None


class MessageOut(BaseModel):
    id: int
    thread_id: str
    role: str
    content: str
    sources: list[SourceOut] = []
    model: str | None = None
    latency_ms: int | None = None
    created_at: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    user_message: MessageOut
    assistant_message: MessageOut


class SearchHit(BaseModel):
    filename: str
    page_start: int
    page_end: int
    score: float
    text: str


class Health(BaseModel):
    status: str
    agent: str
    model: str
    live_model: bool
    version: str
