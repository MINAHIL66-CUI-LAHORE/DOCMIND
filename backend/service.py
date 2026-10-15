"""Chat orchestration: persist the user turn, run the agent, persist the answer."""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Iterator

from .agent import Agent, friendly_error
from .config import Settings
from .database import DEFAULT_TITLE, Database

log = logging.getLogger("docmind.service")


class ChatError(Exception):
    pass


def title_from_text(text: str, limit: int = 48) -> str:
    text = re.sub(r"\s+", " ", text).strip().strip("?!. ")
    if len(text) <= limit:
        return text or DEFAULT_TITLE
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def title_from_filename(filename: str) -> str:
    stem = re.sub(r"\.pdf$", "", filename, flags=re.I)
    return title_from_text(re.sub(r"[_\-]+", " ", stem))


def maybe_autotitle(db: Database, thread_id: str, candidate: str) -> None:
    thread = db.get_thread(thread_id)
    if thread and thread["title"] == DEFAULT_TITLE and candidate:
        db.rename_thread(thread_id, candidate)


class ChatService:
    def __init__(self, db: Database, agent: Agent, settings: Settings):
        self.db = db
        self.agent = agent
        self.settings = settings

    def _history(self, thread_id: str) -> list[dict[str, str]]:
        """Recent turns as plain role/content pairs, starting with a user turn and strictly alternating."""
        rows = self.db.recent_messages(thread_id, self.settings.history_messages)
        merged: list[dict[str, str]] = []
        for row in rows:
            if merged and merged[-1]["role"] == row["role"]:
                merged[-1]["content"] += "\n\n" + row["content"]
            else:
                merged.append({"role": row["role"], "content": row["content"]})
        while merged and merged[0]["role"] != "user":
            merged.pop(0)
        return merged

    def stream_reply(self, thread_id: str, text: str) -> Iterator[dict[str, Any]]:
        history = self._history(thread_id)
        user_msg = self.db.add_message(thread_id, "user", text)
        yield {"type": "user_message", "message": user_msg}
        maybe_autotitle(self.db, thread_id, title_from_text(text))

        started = time.perf_counter()
        final: dict[str, Any] | None = None
        try:
            for event in self.agent.run(thread_id, history, text):
                if event["type"] == "final":
                    final = event
                else:
                    yield event
        except Exception as exc:
            log.exception("agent failed")
            yield {"type": "error", "detail": friendly_error(exc, self.agent)}
            return

        if final is None:  # pragma: no cover - agents always end with a final event
            yield {"type": "error", "detail": "The agent didn't return an answer."}
            return

        assistant = self.db.add_message(
            thread_id,
            "assistant",
            final["answer"],
            sources=final.get("sources") or None,
            model=self.agent.label,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
        yield {"type": "done", "message": assistant}

    def reply(self, thread_id: str, text: str) -> tuple[dict[str, Any], dict[str, Any]]:
        user_msg: dict[str, Any] | None = None
        for event in self.stream_reply(thread_id, text):
            if event["type"] == "user_message":
                user_msg = event["message"]
            elif event["type"] == "error":
                raise ChatError(event["detail"])
            elif event["type"] == "done":
                return user_msg, event["message"]  # type: ignore[return-value]
        raise ChatError("The agent didn't return an answer.")
