"""Pure helpers that turn API data into HTML/text for the UI (no Streamlit calls here)."""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from typing import Any, Iterable

STOPWORDS = frozenset(
    """a about after all also am an and any are as at be been but by can could did do does for from had has have
    how i if in into is it its me my no not of on or our out so some than that the their them then there these they
    this to was we were what when where which who why will with would you your please tell give show explain
    describe document documents pdf file text page pages""".split()
)

_CITE = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)

SUGGESTIONS = (
    "Summarize this document in five bullet points",
    "What are the key facts, dates and numbers?",
    "What questions does this document leave unanswered?",
)


def esc(text: str) -> str:
    return html.escape(text, quote=True)


# ------------------------------------------------------------------------- labels
def page_label(source: dict[str, Any]) -> str:
    a, b = source["page_start"], source["page_end"]
    return f"p.{a}" if a == b else f"pp.{a}–{b}"


def file_size(num: int) -> str:
    for unit in ("B", "KB", "MB"):
        if num < 1024 or unit == "MB":
            return f"{num:.0f} {unit}" if unit == "B" else f"{num:.1f} {unit}"
        num /= 1024
    return f"{num} B"  # pragma: no cover


def relative_time(iso: str, now: datetime | None = None) -> str:
    then = datetime.fromisoformat(iso)
    now = now or datetime.now(timezone.utc)
    seconds = max(0, int((now - then).total_seconds()))
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{seconds // 60} min ago"
    if seconds < 86400:
        return f"{seconds // 3600} h ago"
    if seconds < 86400 * 2:
        return "yesterday"
    if seconds < 86400 * 30:
        return f"{seconds // 86400} days ago"
    return then.strftime("%d %b %Y")


def group_threads(threads: Iterable[dict[str, Any]], now: datetime | None = None) -> list[tuple[str, list[dict[str, Any]]]]:
    """Bucket threads (already newest-first) into Today / Last 7 days / Earlier."""
    now = now or datetime.now(timezone.utc)
    buckets: dict[str, list[dict[str, Any]]] = {"Today": [], "Last 7 days": [], "Earlier": []}
    for thread in threads:
        age = (now - datetime.fromisoformat(thread["updated_at"])).total_seconds()
        key = "Today" if age < 86400 else "Last 7 days" if age < 86400 * 7 else "Earlier"
        buckets[key].append(thread)
    return [(name, items) for name, items in buckets.items() if items]


# --------------------------------------------------------------------- answer html
def query_terms(text: str) -> list[str]:
    seen: list[str] = []
    for word in _WORD.findall(text.lower()):
        if len(word) >= 3 and word not in STOPWORDS and word not in seen:
            seen.append(word)
    return seen


def render_answer(text: str, sources: dict[str, dict[str, Any]]) -> str:
    """Markdown for an answer, with [S1] markers turned into page chips.

    Unknown ids are dropped. A thin space keeps a chip at the start of a line from being
    read as a raw HTML block by the Markdown parser.
    """
    text = text.replace("<", "&lt;")

    def chip(match: re.Match[str]) -> str:
        chips = []
        for sid in re.findall(r"S\d+", match.group(1)):
            src = sources.get(sid)
            if src:
                title = esc(f"{src['filename']}, {page_label(src)}")
                chips.append(f'<span class="cite" title="{title}">{page_label(src)}</span>')
        return "&#8201;" + "".join(chips) if chips else ""

    return _CITE.sub(chip, text)


def excerpt(text: str, terms: list[str], width: int = 640) -> str:
    """A window of ``text`` around the first matching term (or the start)."""
    text = text.strip()
    if len(text) <= width:
        return text
    first = -1
    lowered = text.lower()
    for term in terms:
        idx = lowered.find(term)
        if idx != -1 and (first == -1 or idx < first):
            first = idx
    start = 0 if first == -1 else max(0, first - width // 3)
    if start:
        start = text.rfind(" ", 0, start) + 1 or start
    end = start + width
    if end < len(text):
        end = text.rfind(" ", start, end) if text.rfind(" ", start, end) > start else end
    out = text[start:end].strip()
    return ("…" if start else "") + out + ("…" if end < len(text) else "")


def highlight(text: str, terms: list[str]) -> str:
    """HTML-escape ``text`` and wrap occurrences of the question's words in <mark>."""
    safe = esc(text)
    if not terms:
        return safe
    pattern = re.compile(r"\b(" + "|".join(re.escape(esc(t)) for t in terms) + r")\w*", re.IGNORECASE)
    return pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", safe)


def source_cards(sources: list[dict[str, Any]], question: str = "") -> str:
    terms = query_terms(question)
    cards = []
    for src in sources:
        body = highlight(excerpt(src["text"], terms), terms).replace("\n", "<br>")
        cards.append(
            '<div class="src">'
            f'<div class="src-head"><span class="cite">{esc(page_label(src))}</span>'
            f'<span class="src-file">{esc(src["filename"])}</span></div>'
            f'<div class="src-text">{body}</div></div>'
        )
    return "".join(cards)


def source_summary(sources: list[dict[str, Any]]) -> str:
    n = len(sources)
    pages = sorted({(s["filename"], s["page_start"]) for s in sources})
    label = ", ".join(f"p.{p}" for _, p in pages[:4]) + ("…" if len(pages) > 4 else "")
    return f"{n} source{'s' if n != 1 else ''}  ({label})"


def doc_chips(documents: list[dict[str, Any]]) -> str:
    chips = []
    for d in documents:
        pages = f"{d['page_count']} page{'s' if d['page_count'] != 1 else ''}"
        chips.append(
            f'<span class="docchip"><span class="docchip-name" title="{esc(d["filename"])}">{esc(d["filename"])}</span>'
            f'<span class="docchip-meta">{pages}</span></span>'
        )
    return '<div class="docrow">' + "".join(chips) + "</div>"


def user_bubble(text: str) -> str:
    body = esc(text.replace("\r", "").strip()).replace("\n", "<br>")
    return f'<div class="bubble-row"><div class="bubble">{body}</div></div>'


def status_line(text: str) -> str:
    return f'<div class="status"><span class="pulse"></span>{esc(text)}</div>'


def assistant_header() -> str:
    return '<div class="who"><span class="swatch"></span>DocMind</div>'
