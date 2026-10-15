"""Retrieval agent for any provider that speaks the OpenAI chat-completions protocol.

Gemini, Groq, Ollama and OpenRouter all expose that protocol, so one class covers them. It runs
the same loop as ``ClaudeAgent``: the model calls search_documents / read_pages / list_documents,
reads the passages the database returns, and writes an answer citing them as [S1], [S2], ...
"""

from __future__ import annotations

import json
import logging
from typing import Any, Iterator

from .agent import SYSTEM_PROMPT, TOOLS, SourceRegistry, ToolBox, _describe_call
from .config import Settings
from .database import Database

log = logging.getLogger("docmind.llm_openai")

# Same tools as the Claude agent, in the OpenAI "function" shape.
OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]},
    }
    for t in TOOLS
]

# Smaller models are less disciplined about citing and about when to stop searching.
EXTRA_RULES = """
Reminders for this session
- After you have the passages, write the final answer in plain prose. Put the source id in brackets right after \
each fact it supports, like [S1]. Never invent an id.
- Do at most two or three searches. If the passages don't answer the question, say so instead of searching again.
"""

FALLBACK_SOURCES = 3


class OpenAIAgent:
    def __init__(self, db: Database, settings: Settings, client: Any | None = None):
        self.db = db
        self.settings = settings
        self.label = settings.llm_model
        self.provider = settings.provider
        self.live = True
        if client is None:
            import openai

            client = openai.OpenAI(
                api_key=settings.llm_api_key or "none",
                base_url=settings.llm_base_url,
                timeout=120.0,
                max_retries=2,
            )
        self.client = client

    def _system(self, thread_id: str) -> str:
        docs = self.db.list_documents(thread_id)
        if not docs:
            listing = "No documents have been uploaded to this thread yet; tell the user to upload a PDF."
        else:
            listing = "Documents in this thread: " + "; ".join(f"{d['filename']} ({d['page_count']} pages)" for d in docs)
        return f"{SYSTEM_PROMPT}{EXTRA_RULES}\n{listing}"

    def run(self, thread_id: str, history: list[dict[str, str]], user_message: str) -> Iterator[dict[str, Any]]:
        registry = SourceRegistry()
        toolbox = ToolBox(self.db, self.settings, thread_id, registry)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system(thread_id)},
            *history,
            {"role": "user", "content": user_message},
        ]
        answer = ""

        for round_no in range(self.settings.max_tool_rounds + 1):
            last_round = round_no == self.settings.max_tool_rounds
            request: dict[str, Any] = {
                "model": self.settings.llm_model,
                "messages": messages,
                "tools": OPENAI_TOOLS,
                "max_tokens": self.settings.max_tokens,
                "stream": True,
            }
            if last_round:
                request["tool_choice"] = "none"  # out of rounds: force a written answer

            round_text = ""
            calls: dict[Any, dict[str, str]] = {}
            for chunk in self.client.chat.completions.create(**request):
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                delta = choices[0].delta
                piece = getattr(delta, "content", None)
                if piece:
                    round_text += piece
                    yield {"type": "delta", "text": piece}
                for tc in getattr(delta, "tool_calls", None) or []:
                    index = getattr(tc, "index", None)
                    # Some providers omit the index and send each call whole; give those their own slot.
                    key = index if index is not None else ("whole", len(calls))
                    slot = calls.setdefault(key, {"id": "", "name": "", "args": ""})
                    if getattr(tc, "id", None):
                        slot["id"] = tc.id
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None) and not slot["name"]:
                            slot["name"] = fn.name
                        if getattr(fn, "arguments", None):
                            slot["args"] += fn.arguments

            if not calls or last_round:
                answer = round_text
                break

            # The model is calling tools: anything it said first is not the answer.
            if round_text:
                yield {"type": "reset"}
            ordered = list(calls.values())  # insertion order is the order the model produced them
            prepared = []
            for n, slot in enumerate(ordered):
                prepared.append(
                    {
                        "id": slot["id"] or f"call_{round_no}_{n}",
                        "type": "function",
                        "function": {"name": slot["name"], "arguments": slot["args"] or "{}"},
                    }
                )
            messages.append({"role": "assistant", "content": round_text or None, "tool_calls": prepared})

            for call in prepared:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"]["arguments"])
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be a JSON object")
                except ValueError as exc:
                    result, is_error = f"Could not read the arguments for {name}: {exc}", True
                    args = {}
                else:
                    yield {"type": "status", "text": _describe_call(name, args)}
                    result, is_error = toolbox.run(name, args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": f"Error: {result}" if is_error else result,
                    }
                )
            yield {"type": "retrieved", "sources": registry.all()}

        answer = answer.strip() or "I couldn't put an answer together. Try rephrasing the question."
        sources = registry.cited_in(answer)
        if not sources and registry.all():
            # Smaller models often skip the [S1] markers. Show the best passages that were searched
            # so the answer can still be checked against the document.
            sources = registry.all()[:FALLBACK_SOURCES]
        yield {"type": "final", "answer": answer, "sources": sources, "usage": {}}
