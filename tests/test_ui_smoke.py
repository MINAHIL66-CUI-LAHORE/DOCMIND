"""Drives the real Streamlit script (headless) against a real API server on a free port."""

import socket
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
import httpx  # noqa: E402
import uvicorn  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from backend.main import create_app  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "frontend" / "app.py")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def api_url(settings, monkeypatch):
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(settings), port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            httpx.get(url + "/health", timeout=0.5)
            break
        except Exception:
            time.sleep(0.1)
    monkeypatch.setenv("DOCMIND_API_URL", url)
    yield url
    server.should_exit = True
    thread.join(timeout=5)


def _text(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


def test_ui_flow(api_url, sample_pdf):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception, at.exception
    assert "Ask your PDFs" in _text(at)  # hero when no thread is open

    # create a thread from the hero button -> a thread_id exists on the API
    at.button(key="start_thread").click().run()
    assert not at.exception, at.exception
    assert "Add a PDF to start this thread" in _text(at)
    thread_id = at.session_state["thread_id"]
    assert httpx.get(f"{api_url}/threads/{thread_id}").json()["id"] == thread_id
    assert at.chat_input[0].disabled  # can't chat before a document exists

    # upload through the API (AppTest can't drive file_uploader), then reload the page
    res = httpx.post(
        f"{api_url}/threads/{thread_id}/documents",
        files={"file": ("handbook.pdf", sample_pdf, "application/pdf")},
    )
    assert res.status_code == 201
    at.run()
    assert not at.exception, at.exception
    assert not at.chat_input[0].disabled
    assert "What do you want to know?" in _text(at)

    # ask a question: answer, cited page chip and source card all render
    at.chat_input[0].set_value("How much does a student membership cost?").run()
    assert not at.exception, at.exception
    page = _text(at)
    assert 'class="cite"' in page and "p.2" in page
    assert "25 dollars" in page

    # both turns are persisted and survive a fresh session (conversation history)
    msgs = httpx.get(f"{api_url}/threads/{thread_id}/messages").json()
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    fresh = AppTest.from_file(APP, default_timeout=30)
    fresh.session_state["thread_id"] = thread_id
    fresh.run()
    assert not fresh.exception, fresh.exception
    assert "How much does a student membership cost?" in _text(fresh)


def test_ui_shows_a_helpful_message_when_the_api_is_down(monkeypatch):
    monkeypatch.setenv("DOCMIND_API_URL", f"http://127.0.0.1:{_free_port()}")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception, at.exception
    assert "API isn't responding" in _text(at)
