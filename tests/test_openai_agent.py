"""OpenAIAgent against a fake OpenAI-compatible server, using the real `openai` SDK over HTTP.

This checks the actual wire format: server-sent chunks, tool-call arguments split across chunks,
and error status codes, with no API key or network needed.
"""

import json
import socket
import threading
import time
from dataclasses import replace

import pytest

pytest.importorskip("openai")
import httpx  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402

from backend.agent import ExtractiveAgent, build_agent, friendly_error  # noqa: E402
from backend.chunking import Chunk  # noqa: E402
from backend.config import Settings  # noqa: E402
from backend.llm_openai import OpenAIAgent  # noqa: E402
from backend.service import ChatService  # noqa: E402


def sse(delta, finish=None):
    body = {
        "id": "x",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "fake",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(body)}\n\n"


def tool_call_stream(*, with_index=True, preface="Let me look. "):
    """A model turn that says a few words, then calls search_documents with args split over chunks."""
    yield sse({"role": "assistant", "content": preface})
    if with_index:
        idx = {"index": 0}
        yield sse({"tool_calls": [{**idx, "id": "call_abc", "type": "function", "function": {"name": "search_documents", "arguments": ""}}]})
        yield sse({"tool_calls": [{**idx, "function": {"arguments": '{"query": "student '}}]})
        yield sse({"tool_calls": [{**idx, "function": {"arguments": 'fee"}'}}]}, None)
    else:  # some providers send the whole call at once and leave the index out
        yield sse({"tool_calls": [{"id": "call_abc", "type": "function", "function": {"name": "search_documents", "arguments": '{"query": "student fee"}'}}]})
    yield sse({}, "tool_calls")
    yield "data: [DONE]\n\n"


def text_stream(*pieces):
    yield sse({"role": "assistant", "content": ""})
    for p in pieces:
        yield sse({"content": p})
    yield sse({}, "stop")
    yield "data: [DONE]\n\n"


class FakeServer:
    def __init__(self):
        self.requests: list[dict] = []
        self.mode = "tool_then_answer"
        self.app = FastAPI()

        @self.app.post("/v1/chat/completions")
        async def completions(request: Request):
            body = await request.json()
            self.requests.append(body)
            if self.mode == "401":
                return JSONResponse({"error": {"message": "bad key", "type": "invalid_request_error"}}, status_code=401)
            if self.mode == "429":
                return JSONResponse({"error": {"message": "slow down"}}, status_code=429)
            if self.mode == "413":
                return JSONResponse({"error": {"message": "Request too large"}}, status_code=413)
            if self.mode == "404":
                return JSONResponse({"error": {"message": "model not found"}}, status_code=404)
            has_result = any(m["role"] == "tool" for m in body["messages"])
            if self.mode == "no_tools_needed":
                gen = text_stream("Students pay ", "25 dollars a year ", "[S1].")
            elif has_result:
                gen = text_stream("Students pay 25 dollars a year.") if self.mode == "uncited" else text_stream(
                    "Students pay ", "25 dollars a year ", "[S1]."
                )
            else:
                gen = tool_call_stream(with_index=self.mode != "no_index")
            return StreamingResponse(gen, media_type="text/event-stream")


@pytest.fixture()
def server():
    fake = FakeServer()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(fake.app, port=port, log_level="error"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(100):
        try:
            httpx.get(f"http://127.0.0.1:{port}/docs", timeout=0.5)
            break
        except Exception:
            time.sleep(0.05)
    fake.base_url = f"http://127.0.0.1:{port}/v1"
    yield fake
    srv.should_exit = True
    thread.join(timeout=5)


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


def make_agent(db, settings, server, provider="groq"):
    cfg = replace(settings, provider=provider, llm_api_key="test-key", llm_base_url=server.base_url, llm_model="fake-model")
    return OpenAIAgent(db, cfg), cfg


def run(agent, thread, question="What do students pay?"):
    return list(agent.run(thread, [], question))


def test_streamed_tool_call_then_cited_answer(db, settings, server, thread):
    agent, _ = make_agent(db, settings, server)
    events = run(agent, thread)
    kinds = [e["type"] for e in events]

    assert kinds.count("reset") == 1  # "Let me look." is discarded once the tool call appears
    assert any(e["type"] == "status" and "student fee" in e["text"] for e in events)  # args reassembled from chunks
    final = events[-1]
    assert final["answer"] == "Students pay 25 dollars a year [S1]."
    assert [s["id"] for s in final["sources"]] == ["S1"] and final["sources"][0]["page_start"] == 1

    first, second = server.requests
    assert first["model"] == "fake-model" and first["stream"] is True
    assert first["messages"][0]["role"] == "system" and "DocMind" in first["messages"][0]["content"]
    assert {t["function"]["name"] for t in first["tools"]} == {"search_documents", "list_documents", "read_pages"}
    # the second request replays the assistant tool call and the tool result with its id
    assistant = next(m for m in second["messages"] if m["role"] == "assistant")
    assert assistant["tool_calls"][0]["id"] == "call_abc"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"query": "student fee"}
    result = next(m for m in second["messages"] if m["role"] == "tool")
    assert result["tool_call_id"] == "call_abc" and "[S1] handbook.pdf, page 1" in result["content"]


def test_providers_that_omit_tool_call_index_still_work(db, settings, server, thread):
    server.mode = "no_index"
    agent, _ = make_agent(db, settings, server, provider="gemini")
    events = run(agent, thread)
    assert any(e["type"] == "status" and "student fee" in e["text"] for e in events)  # the call was understood
    final = events[-1]
    assert final["answer"] == "Students pay 25 dollars a year [S1]." and final["sources"][0]["page_start"] == 1
    result = next(m for m in server.requests[1]["messages"] if m["role"] == "tool")
    assert result["tool_call_id"] == "call_abc" and "25 dollars" in result["content"]


def test_missing_citations_fall_back_to_searched_passages(db, settings, server, thread):
    server.mode = "uncited"
    agent, _ = make_agent(db, settings, server)
    final = run(agent, thread)[-1]
    assert final["answer"] == "Students pay 25 dollars a year."  # no [S1] marker in what the model wrote
    assert final["sources"] and "25 dollars" in final["sources"][0]["text"]  # searched passages still shown


def test_chat_without_tools_and_full_service_persistence(db, settings, server, thread):
    server.mode = "no_tools_needed"
    agent, cfg = make_agent(db, settings, server, provider="ollama")
    svc = ChatService(db, agent, cfg)
    user, assistant = svc.reply(thread, "hello")
    assert assistant["content"].startswith("Students pay") and assistant["model"] == "fake-model"
    assert [m["role"] for m in db.list_messages(thread)] == ["user", "assistant"]


@pytest.mark.parametrize(
    "mode,provider,needle",
    [
        ("401", "gemini", "key was rejected"),
        ("429", "groq", "rate limit"),
        ("413", "groq", "DOCMIND_TOP_K"),
        ("404", "ollama", "ollama pull"),
    ],
)
def test_provider_errors_become_actionable_messages(db, settings, server, thread, mode, provider, needle):
    server.mode = mode
    agent, cfg = make_agent(db, settings, server, provider=provider)
    agent.client.max_retries = 0
    events = list(ChatService(db, agent, cfg).stream_reply(thread, "hello"))
    assert events[-1]["type"] == "error" and needle in events[-1]["detail"]
    assert [m["role"] for m in db.list_messages(thread)] == ["user"]  # the question is kept


def test_connection_error_mentions_ollama(db, settings, thread):
    cfg = replace(settings, provider="ollama", llm_api_key="ollama", llm_base_url="http://127.0.0.1:9/v1", llm_model="llama3.1")
    agent = OpenAIAgent(db, cfg)
    agent.client.max_retries = 0
    events = list(ChatService(db, agent, cfg).stream_reply(thread, "hello"))
    assert "Couldn't reach Ollama" in events[-1]["detail"]


# ---------------------------------------------------------------- configuration
@pytest.fixture()
def clean_env(monkeypatch):
    for name in (
        "ANTHROPIC_API_KEY", "DOCMIND_PROVIDER", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY",
        "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "DOCMIND_TOP_K",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_no_keys_means_search_only(clean_env, db):
    cfg = Settings.from_env()
    assert cfg.provider == "none"
    assert isinstance(build_agent(db, cfg), ExtractiveAgent)


def test_provider_is_detected_from_whichever_key_is_present(clean_env):
    clean_env.setenv("GEMINI_API_KEY", "g")
    cfg = Settings.from_env()
    assert (cfg.provider, cfg.llm_api_key) == ("gemini", "g")
    assert cfg.llm_base_url.startswith("https://generativelanguage.googleapis.com") and cfg.llm_model

    clean_env.delenv("GEMINI_API_KEY")
    clean_env.setenv("GROQ_API_KEY", "q")
    cfg = Settings.from_env()
    assert cfg.provider == "groq" and cfg.search_top_k == 4 and cfg.history_messages == 8  # tuned for free limits
    clean_env.setenv("DOCMIND_TOP_K", "9")
    assert Settings.from_env().search_top_k == 9  # explicit setting wins


def test_ollama_needs_no_key_and_anthropic_wins_when_present(clean_env, db):
    clean_env.setenv("DOCMIND_PROVIDER", "ollama")
    cfg = Settings.from_env()
    assert cfg.llm_base_url == "http://localhost:11434/v1" and cfg.llm_api_key
    assert isinstance(build_agent(db, cfg), OpenAIAgent)

    clean_env.delenv("DOCMIND_PROVIDER")
    clean_env.setenv("ANTHROPIC_API_KEY", "a")
    clean_env.setenv("GROQ_API_KEY", "q")
    assert Settings.from_env().provider == "anthropic"


def test_incomplete_provider_config_falls_back_to_search_only(clean_env, db):
    clean_env.setenv("DOCMIND_PROVIDER", "gemini")  # chosen but no key
    assert isinstance(build_agent(db, Settings.from_env()), ExtractiveAgent)
    clean_env.setenv("DOCMIND_PROVIDER", "custom")  # needs base URL and model
    clean_env.setenv("LLM_API_KEY", "k")
    assert isinstance(build_agent(db, Settings.from_env()), ExtractiveAgent)
    clean_env.setenv("LLM_BASE_URL", "http://x/v1")
    clean_env.setenv("LLM_MODEL", "m")
    assert isinstance(build_agent(db, Settings.from_env()), OpenAIAgent)


def test_health_reports_the_active_provider(clean_env, tmp_path):
    from fastapi.testclient import TestClient

    from backend.main import create_app

    clean_env.setenv("DOCMIND_PROVIDER", "ollama")
    clean_env.setenv("DOCMIND_DATA_DIR", str(tmp_path))
    body = TestClient(create_app()).get("/health").json()
    assert body["agent"] == "ollama" and body["live_model"] is True and body["model"] == "llama3.1"


def test_friendly_error_handles_plain_strings():
    assert "failed" in friendly_error(RuntimeError("boom"), "some-model")
