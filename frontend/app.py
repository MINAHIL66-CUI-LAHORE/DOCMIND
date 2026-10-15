"""DocMind: Streamlit interface.

Run with:  streamlit run frontend/app.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from frontend import theme, views  # noqa: E402
from frontend.api import ApiError, DocMindClient  # noqa: E402

API_URL = os.getenv("DOCMIND_API_URL", "http://127.0.0.1:8000")
DEFAULT_TITLE = "New thread"

st.set_page_config(page_title="DocMind", page_icon=":material/menu_book:", layout="wide", initial_sidebar_state="expanded")
theme.inject()


@st.cache_resource
def get_client(url: str) -> DocMindClient:
    return DocMindClient(url)


client = get_client(API_URL)
ss = st.session_state
ss.setdefault("thread_id", None)
ss.setdefault("uploader_n", 0)
ss.setdefault("flash", [])
ss.setdefault("pending_prompt", None)
ss.setdefault("booted", False)


# ------------------------------------------------------------------------- state
def flash(kind: str, text: str) -> None:
    ss.flash.append((kind, text))


def select_thread(thread_id: str | None) -> None:
    ss.thread_id = thread_id
    ss.uploader_n += 1
    if thread_id:
        st.query_params["thread"] = thread_id
    else:
        st.query_params.clear()


def create_thread() -> None:
    try:
        select_thread(client.create_thread()["id"])
    except ApiError as exc:
        flash("error", str(exc))


def rename_thread(thread_id: str) -> None:
    title = (ss.get(f"rename_{thread_id}") or "").strip()
    if not title:
        return
    try:
        client.rename_thread(thread_id, title)
    except ApiError as exc:
        flash("error", str(exc))


def remove_document(thread_id: str, doc_id: str, name: str) -> None:
    try:
        client.delete_document(thread_id, doc_id)
        flash("success", f"Removed {name}.")
    except ApiError as exc:
        flash("error", str(exc))


def use_suggestion(text: str) -> None:
    ss.pending_prompt = text


if not ss.booted:  # restore the open thread after a browser refresh
    ss.booted = True
    if not ss.thread_id and st.query_params.get("thread"):
        ss.thread_id = st.query_params["thread"]


# --------------------------------------------------------------------- API check
health = client.health()
if health is None:
    st.markdown(
        f'<div class="error-box"><b>The DocMind API isn\'t responding.</b><br>'
        f"The interface looks for it at <code>{views.esc(API_URL)}</code>. Start it with "
        "<code>python run.py</code>, or <code>uvicorn backend.main:create_app --factory</code>, then reload this page.</div>",
        unsafe_allow_html=True,
    )
    st.stop()

try:
    threads = client.list_threads()
except ApiError as exc:
    st.error(str(exc))
    st.stop()


# ----------------------------------------------------------------------- sidebar
def render_sidebar() -> None:
    with st.sidebar:
        st.markdown('<div class="brand">DocMind</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="side-note">Chat with your PDFs and read the exact passages behind every answer.</div>',
            unsafe_allow_html=True,
        )
        st.button("New thread", key="new_thread", type="primary", on_click=create_thread, use_container_width=True)

        visible = threads
        if len(threads) > 5:
            needle = st.text_input("Search threads", placeholder="Search threads", label_visibility="collapsed", key="thread_search")
            if needle:
                visible = [t for t in threads if needle.lower() in t["title"].lower()]

        if not threads:
            st.markdown('<div class="side-note">No threads yet. Your conversations will be listed here.</div>', unsafe_allow_html=True)
        elif not visible:
            st.markdown('<div class="side-note">No thread matches that search.</div>', unsafe_allow_html=True)

        for group, items in views.group_threads(visible):
            st.markdown(f'<div class="side-group">{group}</div>', unsafe_allow_html=True)
            for t in items:
                active = t["id"] == ss.thread_id
                st.button(
                    t["title"],
                    key=f"thread_active_{t['id']}" if active else f"thread_{t['id']}",
                    on_click=select_thread,
                    args=(t["id"],),
                    help=f"{t['document_count']} document(s), {t['message_count']} message(s), updated {views.relative_time(t['updated_at'])}",
                    use_container_width=True,
                )

        if health.get("live_model"):
            engine = f'<span class="dot"></span><b>Answering with {views.esc(health["model"])}</b>'
        else:
            engine = (
                '<span class="dot off"></span><b>Search-only mode.</b> Set up an AI provider in your .env file '
                "(a free one works) and restart to get written answers."
            )
        st.markdown(f'<div class="engine">{engine}</div>', unsafe_allow_html=True)


render_sidebar()


# -------------------------------------------------------------------- flash notes
for kind, text in ss.flash:
    (st.toast if kind == "success" else st.error)(text)
ss.flash = []


# ------------------------------------------------------------------- no thread yet
def render_hero() -> None:
    left, right = st.columns([1.05, 0.95], gap="large", vertical_alignment="center")
    with left:
        st.markdown(
            '<div class="hero-copy"><h1>Ask your PDFs. See the page behind every answer.</h1>'
            "<p>Upload a PDF, ask in plain language, and check each answer against the passage it came from.</p></div>",
            unsafe_allow_html=True,
        )
        st.button("Start a thread", key="start_thread", type="primary", on_click=create_thread)
    with right:
        st.markdown(
            '<div class="page-art"><div class="title"></div>'
            '<div class="ln" style="width:96%"></div><div class="ln hl" style="width:88%"></div>'
            '<div class="ln hl" style="width:64%"></div><div class="ln" style="width:92%"></div>'
            '<div class="ln" style="width:70%"></div><div class="ln hl" style="width:82%"></div>'
            '<div class="ln" style="width:40%"></div>'
            '<div class="note">Students pay 25 dollars a year. <span class="cite">p.2</span></div></div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="howto">'
        "<div><b>Create a thread</b><span>A thread keeps one conversation and its documents together.</span></div>"
        "<div><b>Add PDFs</b><span>DocMind reads the text, splits it into passages and indexes them.</span></div>"
        "<div><b>Ask and check</b><span>Answers cite pages. Open Sources to read the original passage.</span></div>"
        "</div>"
        '<div class="side-note" style="color:#5B6086 !important;margin-top:1.4rem">'
        "No PDF handy? Try <code>samples/orchard-lane-handbook.pdf</code> from the project folder.</div>",
        unsafe_allow_html=True,
    )


thread = None
if ss.thread_id:
    try:
        thread = client.get_thread(ss.thread_id)
    except ApiError as exc:
        st.error(str(exc))
        st.stop()
    if thread is None:
        select_thread(None)

if thread is None:
    render_hero()
    st.stop()

thread_id = thread["id"]
documents = thread["documents"]


# ------------------------------------------------------------------ uploads
def ingest(files) -> None:
    for f in files:
        with st.spinner(f"Reading {f.name} and splitting it into passages…"):
            try:
                doc = client.upload_document(thread_id, f.name, f.getvalue())
                flash("success", f"Added {doc['filename']}: {doc['page_count']} pages, {doc['chunk_count']} passages.")
            except ApiError as exc:
                flash("error", f"{f.name}: {exc}")
    ss.uploader_n += 1
    st.rerun()


@st.dialog("Delete this thread?")
def confirm_delete() -> None:
    st.write(f"“{thread['title']}”, its documents and its {thread['message_count']} messages will be removed. This can't be undone.")
    a, b = st.columns(2)
    if a.button("Delete thread", type="primary", use_container_width=True):
        try:
            client.delete_thread(thread_id)
            select_thread(None)
            flash("success", "Thread deleted.")
        except ApiError as exc:
            flash("error", str(exc))
        st.rerun()
    if b.button("Keep it", use_container_width=True):
        st.rerun()


messages = client.list_messages(thread_id)

# ------------------------------------------------------------------ header
title_col, docs_col, more_col = st.columns([5, 1.7, 1.2], vertical_alignment="center")
with title_col:
    passages = sum(d["chunk_count"] for d in documents)
    sub = (
        f"{len(documents)} document{'s' if len(documents) != 1 else ''}, {passages} passages indexed"
        if documents
        else "No documents yet"
    )
    st.markdown(
        f'<div class="thread-title">{views.esc(thread["title"])}</div><div class="thread-sub">{sub}</div>',
        unsafe_allow_html=True,
    )

with docs_col:
    with st.popover(f"Documents ({len(documents)})", icon=":material/description:", use_container_width=True):
        for d in documents:
            st.markdown(
                f"**{views.esc(d['filename'])}**  \n"
                f"{d['page_count']} pages, {d['chunk_count']} passages, {views.file_size(d['size_bytes'])}"
            )
            st.button(
                "Remove",
                key=f"rm_{d['id']}",
                on_click=remove_document,
                args=(thread_id, d["id"], d["filename"]),
            )
        if documents:
            st.divider()
        pop_files = st.file_uploader(
            "Add PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"pop_uploader_{ss.uploader_n}",
            help="Text-based PDFs up to 25 MB each.",
        )
        if pop_files:
            ingest(pop_files)

with more_col:
    with st.popover("More", icon=":material/more_horiz:", use_container_width=True):
        st.text_input("Thread name", value=thread["title"], key=f"rename_{thread_id}", max_chars=120)
        st.button("Save name", on_click=rename_thread, args=(thread_id,), use_container_width=True)
        if messages:
            try:
                st.download_button(
                    "Export as Markdown",
                    data=client.export_thread(thread_id),
                    file_name=f"{thread['title'][:40].strip() or 'thread'}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            except ApiError as exc:
                st.caption(str(exc))
        if st.button("Delete thread…", use_container_width=True):
            confirm_delete()

if documents:
    st.markdown(views.doc_chips(documents), unsafe_allow_html=True)

# ------------------------------------------------------------------ empty states
if not documents:
    st.markdown(
        '<div class="drop-title">Add a PDF to start this thread</div>'
        '<div class="drop-sub">DocMind reads the text, so scanned pages without selectable text can\'t be searched.</div>',
        unsafe_allow_html=True,
    )
    inline_files = st.file_uploader(
        "Drop PDFs here",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"inline_uploader_{ss.uploader_n}",
        label_visibility="collapsed",
    )
    if inline_files:
        ingest(inline_files)


# ------------------------------------------------------------------ chat history
def render_assistant(msg: dict, question: str) -> None:
    sources = {s["id"]: s for s in msg["sources"]}
    with st.container(key=f"msg_{msg['id']}"):
        st.markdown(views.assistant_header(), unsafe_allow_html=True)
        st.markdown(views.render_answer(msg["content"], sources), unsafe_allow_html=True)
        if msg["sources"]:
            with st.expander(views.source_summary(msg["sources"])):
                st.markdown(views.source_cards(msg["sources"], question), unsafe_allow_html=True)
        if msg.get("latency_ms") and msg.get("model"):
            st.markdown(
                f'<div class="meta">Answered by {views.esc(msg["model"])} in {msg["latency_ms"] / 1000:.1f} s</div>',
                unsafe_allow_html=True,
            )


history = st.container()
with history:
    last_question = ""
    for msg in messages:
        if msg["role"] == "user":
            last_question = msg["content"]
            st.markdown(views.user_bubble(msg["content"]), unsafe_allow_html=True)
        else:
            render_assistant(msg, last_question)

    if documents and not messages:
        st.markdown(
            "<div class='empty'><h3>What do you want to know?</h3>"
            "<p>Ask about anything in your documents, or start with one of these.</p></div>",
            unsafe_allow_html=True,
        )
        for i, suggestion in enumerate(views.SUGGESTIONS):
            st.button(suggestion, key=f"sug_{i}", on_click=use_suggestion, args=(suggestion,))


# ------------------------------------------------------------------ ask a question
def stream_answer(prompt: str) -> None:
    st.markdown(views.user_bubble(prompt), unsafe_allow_html=True)
    title_was_default = thread["title"] == DEFAULT_TITLE
    with st.container(key="msg_live"):
        st.markdown(views.assistant_header(), unsafe_allow_html=True)
        status = st.empty()
        body = st.empty()
        status.markdown(views.status_line("Reading your question"), unsafe_allow_html=True)

        text, sources, final, last_paint = "", {}, None, 0.0
        try:
            for event in client.chat_stream(thread_id, prompt):
                kind = event["type"]
                if kind == "status":
                    status.markdown(views.status_line(event["text"]), unsafe_allow_html=True)
                elif kind == "retrieved":
                    sources = {s["id"]: s for s in event["sources"]}
                elif kind == "reset":
                    text = ""
                    body.empty()
                elif kind == "delta":
                    text += event["text"]
                    if time.monotonic() - last_paint > 0.05:
                        status.empty()
                        body.markdown(views.render_answer(text, sources) + ' <span class="caret"></span>', unsafe_allow_html=True)
                        last_paint = time.monotonic()
                elif kind == "done":
                    final = event["message"]
                elif kind == "error":
                    raise ApiError(event["detail"])
        except ApiError as exc:
            status.empty()
            body.markdown(f'<div class="error-box"><b>That didn\'t work.</b> {views.esc(str(exc))}</div>', unsafe_allow_html=True)
            return

        status.empty()
        body.empty()
        if final is None:
            st.markdown('<div class="error-box">The answer was cut off before it finished. Send the message again.</div>', unsafe_allow_html=True)
            return
        render_assistant_inline(final, prompt)

    if title_was_default:  # the first message names the thread; refresh the sidebar
        st.rerun()


def render_assistant_inline(msg: dict, question: str) -> None:
    sources = {s["id"]: s for s in msg["sources"]}
    st.markdown(views.render_answer(msg["content"], sources), unsafe_allow_html=True)
    if msg["sources"]:
        with st.expander(views.source_summary(msg["sources"])):
            st.markdown(views.source_cards(msg["sources"], question), unsafe_allow_html=True)
    if msg.get("latency_ms") and msg.get("model"):
        st.markdown(
            f'<div class="meta">Answered by {views.esc(msg["model"])} in {msg["latency_ms"] / 1000:.1f} s</div>',
            unsafe_allow_html=True,
        )


typed = st.chat_input(
    "Ask about your documents" if documents else "Add a PDF to start asking",
    disabled=not documents,
    max_chars=4000,
)
prompt = typed or ss.pending_prompt
ss.pending_prompt = None
if prompt and documents:
    with history:
        stream_answer(prompt)
