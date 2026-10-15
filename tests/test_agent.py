"""Exercises the Claude tool-use loop with a scripted fake of the Anthropic client."""

from types import SimpleNamespace

import pytest

from backend.agent import ClaudeAgent, SourceRegistry
from backend.chunking import Chunk
from backend.service import ChatService


def block_text(text):
    return SimpleNamespace(type="text", text=text)


def block_tool(id_, name, **args):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=args)


class FakeStream:
    def __init__(self, texts, content, stop_reason):
        self._texts, self._final = texts, SimpleNamespace(
            content=content, stop_reason=stop_reason, usage=SimpleNamespace(input_tokens=10, output_tokens=5)
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @property
    def text_stream(self):
        yield from self._texts

    def get_final_message(self):
        return self._final


class FakeClient:
    """Returns the scripted rounds in order and records every request."""

    def __init__(self, rounds):
        self.rounds, self.calls = list(rounds), []
        self.messages = self

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        return self.rounds.pop(0)


@pytest.fixture()
def thread(db):
    t = db.create_thread()
    texts = ["Students pay 25 dollars per year.", "The workshop opens on Tuesday."]
    db.add_document(
        t["id"],
        filename="handbook.pdf",
        sha256="h",
        size_bytes=1,
        pages=texts,
        chunks=[Chunk(i, i + 1, i + 1, x) for i, x in enumerate(texts)],
    )
    return t["id"]


def test_tool_loop_searches_then_answers_with_citations(db, settings, thread):
    client = FakeClient(
        [
            FakeStream(["Let me check."], [block_text("Let me check."), block_tool("t1", "search_documents", query="student fee")], "tool_use"),
            FakeStream(["Students pay ", "25 dollars a year [S1]."], [block_text("x")], "end_turn"),
        ]
    )
    agent = ClaudeAgent(db, settings, client=client)
    events = list(agent.run(thread, [], "What do students pay?"))
    kinds = [e["type"] for e in events]

    assert kinds.count("reset") == 1  # the "Let me check." preface is discarded
    assert any(e["type"] == "status" and "student fee" in e["text"] for e in events)
    final = events[-1]
    assert final["type"] == "final"
    assert final["answer"] == "Students pay 25 dollars a year [S1]."
    assert [s["id"] for s in final["sources"]] == ["S1"]
    assert final["sources"][0]["page_start"] == 1 and "25 dollars" in final["sources"][0]["text"]

    # the tool result went back to the model, with the passage and its id
    second_request = client.calls[1]["messages"]
    tool_result = second_request[-1]["content"][0]
    assert tool_result["type"] == "tool_result" and "[S1] handbook.pdf, page 1" in tool_result["content"]
    assert client.calls[0]["model"] == settings.model and client.calls[0]["tools"]


def test_uncited_or_unknown_ids_are_not_returned_as_sources(db, settings, thread):
    client = FakeClient(
        [
            FakeStream([], [block_tool("t1", "search_documents", query="students")], "tool_use"),
            FakeStream(["Answer [S9]."], [], "end_turn"),
        ]
    )
    final = list(ClaudeAgent(db, settings, client=client).run(thread, [], "q"))[-1]
    assert final["sources"] == []


def test_read_pages_and_errors_are_handled(db, settings, thread):
    client = FakeClient(
        [
            FakeStream([], [block_tool("a", "read_pages", start_page=2), block_tool("b", "read_pages", start_page=99)], "tool_use"),
            FakeStream(["Opens Tuesday [S1]."], [], "end_turn"),
        ]
    )
    final = list(ClaudeAgent(db, settings, client=client).run(thread, [], "when?"))[-1]
    assert final["sources"][0]["page_start"] == 2
    results = client.calls[1]["messages"][-1]["content"]
    assert results[0]["is_error"] is False and results[1]["is_error"] is True


def test_history_is_sent_and_tool_rounds_are_capped(db, settings, thread):
    from dataclasses import replace

    capped = replace(settings, max_tool_rounds=1)
    client = FakeClient(
        [
            FakeStream([], [block_tool("a", "list_documents")], "tool_use"),
            FakeStream(["Done."], [], "end_turn"),
        ]
    )
    history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "reply"}]
    list(ClaudeAgent(db, capped, client=client).run(thread, history, "now"))
    assert client.calls[0]["messages"][:2] == history
    assert client.calls[-1]["tool_choice"] == {"type": "none"}  # last round forces a plain answer
    assert client.calls[-1]["tools"]  # tools stay defined because earlier turns used them
    assert "tool_choice" not in client.calls[0]


def test_service_persists_sources_and_merges_history(db, settings, thread):
    client = FakeClient([FakeStream(["Hi [S1]"], [], "end_turn")])
    # no retrieval happened, so [S1] is unknown and no source is stored
    svc = ChatService(db, ClaudeAgent(db, settings, client=client), settings)
    user, assistant = svc.reply(thread, "hello")
    assert assistant["sources"] == [] and assistant["model"] == settings.model

    db.add_message(thread, "user", "second user turn in a row")
    hist = svc._history(thread)
    assert [m["role"] for m in hist] == ["user", "assistant", "user"]


def test_agent_errors_become_friendly_messages(db, settings, thread):
    import anthropic
    import httpx

    class Boom:
        messages = None

        def __init__(self):
            self.messages = self

        def stream(self, **kw):
            raise anthropic.AuthenticationError(
                "bad key",
                response=httpx.Response(401, request=httpx.Request("POST", "https://x")),
                body=None,
            )

    svc = ChatService(db, ClaudeAgent(db, settings, client=Boom()), settings)
    events = list(svc.stream_reply(thread, "hello"))
    assert events[-1]["type"] == "error" and "API key" in events[-1]["detail"]
    # the user's message is still stored even though the agent failed
    assert [m["role"] for m in db.list_messages(thread)] == ["user"]


def test_source_registry_dedupes():
    reg = SourceRegistry()
    kw = dict(document_id="d", filename="f", page_start=1, page_end=1, text="t")
    assert reg.add(("chunk", 1), **kw) == "S1"
    assert reg.add(("chunk", 1), **kw) == "S1"
    assert reg.add(("chunk", 2), **kw) == "S2"
    assert [s["id"] for s in reg.cited_in("see [S2, S1] and [S2]")] == ["S2", "S1"]


def test_extractive_snippet_picks_the_relevant_sentences():
    from backend.agent import best_snippet

    text = (
        "Welcome to the cooperative and its many friendly volunteers. " * 6
        + "Fees are non-refundable after 30 days. Within the first 30 days, a member can request a full refund. "
        + "Closing remarks and thanks to everyone who came along this year. " * 6
    )
    snippet = best_snippet(text, "What is the refund policy?", width=200)
    assert "refund" in snippet and len(snippet) <= 205
    assert best_snippet("Short text.", "anything") == "Short text."
