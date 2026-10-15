# DocMind

Chat with your PDFs and read the exact passages behind every answer.

Upload a PDF into a **thread**, and an agent answers questions about it by retrieving passages from a
knowledge database. Every question and answer is stored, so a thread can be reopened later with its full
history. Answers cite page numbers, and each citation opens the original passage with your search words
highlighted.

```
Streamlit UI  ──HTTP/SSE──▶  FastAPI  ──▶  Agent (Claude, tool use)
                                │              │  search_documents / read_pages / list_documents
                                ▼              ▼
                         SQLite: threads, documents, pages, chunks (+ FTS5), messages
                                   Qdrant: one embedding per chunk (vector database)
```

## Quick start

**Windows (PowerShell)**

```powershell
cd docmind
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
notepad .env                     # pick ONE AI option and remove the leading "#" from its lines
.venv\Scripts\python run.py
```

**macOS / Linux**

```bash
cd docmind
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env             # edit it: pick ONE AI option
python run.py
```

Then open **http://127.0.0.1:8501**. Interactive API docs are at http://127.0.0.1:8000/docs.

Try it with `samples/orchard-lane-handbook.pdf` (a small fictional handbook), for example:
*"How much does a student membership cost?"*, *"What happens if a loan bike is stolen?"*,
*"How many members are needed for a quorum?"*

### Choosing the AI that writes the answers

DocMind works with several providers. Set one in `.env` (the file has copy-ready blocks):

| Provider | Cost | Setup | Notes |
| --- | --- | --- | --- |
| **Ollama** | Free, runs on your computer | Install from ollama.com, run `ollama pull llama3.1`, set `DOCMIND_PROVIDER=ollama` | No key, no limits, private. Speed depends on your hardware |
| **Google Gemini** | Free tier | Key from aistudio.google.com/apikey, set `DOCMIND_PROVIDER=gemini` and `GEMINI_API_KEY` | Limits vary per model; see AI Studio |
| **Groq** | Free plan | Key from console.groq.com/keys, set `DOCMIND_PROVIDER=groq` and `GROQ_API_KEY` | Small per-minute token limit, so DocMind sends fewer passages (`DOCMIND_TOP_K=4`) |
| **OpenRouter** | Some free models | Key from openrouter.ai/keys, pick a model that supports tool calling | Set `LLM_MODEL` yourself |
| **Custom** | Depends | Any OpenAI-compatible URL (LM Studio, vLLM, ...) | Set `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` |
| **Anthropic Claude** | Paid | Key from platform.claude.com | Strongest at following the citation rules |

If no provider is configured, DocMind runs in *search-only mode*: it retrieves and shows the best-matching
passages instead of writing an answer. The sidebar always shows which mode is active. Free providers and
small local models are weaker at citing: when a model forgets its `[S1]` markers, DocMind still shows the
passages that were searched so the answer can be checked against the document. Provider free tiers change,
so check each provider's own pages for current limits and model names.

### Docker

```bash
cp .env.example .env            # add your key
docker compose up --build
```

Three things run: the **Qdrant** vector database (not published to the outside), the API on port 8000 and the UI on
port 8501. The SQLite file and the downloaded embedding model are kept in the `docmind-data` volume, and the vectors
in the `qdrant-data` volume, so everything survives restarts and rebuilds. The container has a health
check on `/health`, and `.env` is optional (without it DocMind starts in search-only mode).

### Deploying

Any host that runs Docker works the same way:

1. Copy the project to the server (or connect the repository to the host).
2. `cp .env.example .env` and set one AI provider key (never commit `.env`).
3. `docker compose up -d --build`
4. Open port 8501 (UI). Keep port 8000 (API) private unless you need it; the UI reaches it inside the container.
5. Put HTTPS and a login in front (a reverse proxy such as Caddy or nginx), because DocMind has no authentication.

The app keeps its data on disk, so use a host with a **persistent disk or volume** (a VPS, Railway or Render with a
disk, Fly.io with a volume). Hosts with an ephemeral filesystem lose threads and vectors on every restart.

## How it works

| Step | What happens | Where |
| --- | --- | --- |
| 1. Create a thread | `POST /threads` returns a `thread_id` (a 32-character id) | `backend/main.py` |
| 2. Upload a PDF | Text is extracted per page, cleaned (hyphenation, ligatures, line wraps), split into overlapping ~1000-character passages that never cross a page, and indexed | `ingestion.py`, `chunking.py` |
| 3. Ask | The user message is saved, then the agent runs | `service.py` |
| 4. Retrieve | Claude calls tools to search the thread's passages (SQLite FTS5, BM25 ranking, stemming) or read whole pages, and can search several times with different wording | `agent.py`, `retrieval.py` |
| 5. Answer | Claude writes an answer citing sources as `[S1]`; the cited passages are stored with the answer | `agent.py` |
| 6. History | Both the question and the answer are in the `messages` table; reopening a thread replays them with their sources | `database.py` |

Knowledge is **scoped to a thread**: the agent only ever sees documents uploaded to the thread it is
attached to, so threads can't leak into each other.

### Hybrid search (keyword + meaning)

Retrieval combines two methods and merges them with reciprocal rank fusion (`backend/retrieval.py`):

- **Keyword search**: SQLite FTS5 with BM25 ranking and stemming. Exact words, names, numbers and codes.
- **Vector search (Qdrant)**: every passage gets a vector when it is uploaded (`backend/embeddings.py`) and the
  vector is stored in the **Qdrant vector database** (`backend/vectorstore.py`, cosine similarity, one collection per
  embedding model). Every vector carries its `thread_id` and `document_id`, and each search filters on them, so a
  search never leaves its thread. With `QDRANT_URL` set it talks to a Qdrant server (docker-compose runs one);
  without it, it uses an embedded Qdrant stored in `data/qdrant`, so local development needs no extra install. A question is embedded too and compared by cosine similarity, so "how do I get my
  money back" can find a passage about "reimbursement".

Embeddings run locally and free through `fastembed` (no PyTorch). The default model,
`paraphrase-multilingual-MiniLM-L12-v2` (about 220 MB, downloaded on first use), handles English and Urdu.

| `DOCMIND_EMBEDDINGS` | Meaning |
| --- | --- |
| unset or `auto` | Use the default model if `fastembed` is installed and the model can be loaded |
| `off` | Keyword search only |
| a model name | Any model supported by fastembed, for example `intfloat/multilingual-e5-large` |

If the model can't be loaded (package missing, no internet on first run), DocMind logs a warning and keeps
working with keyword search. PDFs uploaded before embeddings were enabled stay keyword-searchable; re-upload
them to get vectors. Changing the model also needs a re-upload, because vectors from different models are never mixed.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/threads` | Create a thread, returns `id` (the `thread_id`) |
| `GET` | `/threads` | List threads, newest first |
| `GET` / `PATCH` / `DELETE` | `/threads/{id}` | Read (with documents), rename, delete |
| `POST` | `/threads/{id}/documents` | Upload a PDF (multipart, field `file`) |
| `DELETE` | `/threads/{id}/documents/{doc_id}` | Remove a document and its passages |
| `POST` | `/threads/{id}/chat` | Ask a question, returns the stored user and assistant messages |
| `POST` | `/threads/{id}/chat/stream` | Same, as server-sent events: `status`, `delta`, `reset`, `retrieved`, `done`, `error` |
| `GET` | `/threads/{id}/messages` | Full conversation history with sources |
| `GET` | `/threads/{id}/search?q=` | Run the retriever directly (debugging) |
| `GET` | `/threads/{id}/export` | Conversation as Markdown |
| `GET` | `/health` | Which agent is active |

```bash
TID=$(curl -s -X POST localhost:8000/threads | python -c "import sys,json;print(json.load(sys.stdin)['id'])")
curl -F "file=@samples/orchard-lane-handbook.pdf" localhost:8000/threads/$TID/documents
curl -X POST localhost:8000/threads/$TID/chat -H 'content-type: application/json' \
     -d '{"message":"What is the refund policy?"}'
```

## Configuration

All settings are environment variables (or `.env`). See `.env.example`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `DOCMIND_PROVIDER` | detected | `ollama`, `gemini`, `groq`, `openrouter`, `custom` or `anthropic`. If unset, DocMind uses whichever API key it finds; with none, search-only mode |
| `GEMINI_API_KEY` / `GROQ_API_KEY` / `OPENROUTER_API_KEY` | none | Key for that provider |
| `LLM_MODEL` / `LLM_BASE_URL` / `LLM_API_KEY` | provider default | Override the model, endpoint or key |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | none / `claude-sonnet-5-5` | Use Claude |
| `DOCMIND_DATA_DIR` | `data` | Folder for the SQLite file (and the embedded Qdrant folder `data/qdrant` when no server is used) |
| `QDRANT_URL` / `QDRANT_API_KEY` | none | Qdrant server to use (docker-compose sets `http://qdrant:6333`). Unset = embedded Qdrant |
| `DOCMIND_API_URL` | `http://127.0.0.1:8000` | Where the UI finds the API |
| `DOCMIND_MAX_UPLOAD_MB` | `25` | Upload size limit (also set `server.maxUploadSize` in `.streamlit/config.toml`) |
| `DOCMIND_CHUNK_SIZE` / `DOCMIND_CHUNK_OVERLAP` | `1000` / `150` | Passage size in characters |
| `DOCMIND_TOP_K` | `6` | Passages returned per search |

## Project layout

```
backend/
  main.py        FastAPI routes (app factory)
  database.py    SQLite schema + queries (FTS5 index kept in sync by triggers)
  vectorstore.py Qdrant vector database: add / query / delete passage vectors
  ingestion.py   PDF -> pages -> chunks -> database
  chunking.py    page-aware, sentence-aware chunker
  retrieval.py   FTS5 query building + BM25 search
  agent.py       tools, source tracking, Claude agent, search-only fallback
  llm_openai.py  same agent loop for Gemini, Groq, Ollama, OpenRouter, custom
  service.py     persists both sides of a conversation, auto-titles threads
frontend/
  app.py         Streamlit app
  api.py         HTTP client
  views.py       HTML/markdown helpers (citations, highlighting, source cards)
  theme.py       all CSS
tests/           pytest suite (chunking, database, API, agent loop, UI flow)
samples/         a small PDF to try
run.py           starts API + UI together
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The Claude loop is tested with a scripted fake client, and the other providers against a fake OpenAI-compatible
server that streams real server-sent chunks to the real `openai` SDK, so the suite needs no API key or network. The UI test drives the real Streamlit script against a real API server.

## Limits and next steps

- **Scanned PDFs** have no selectable text and are rejected with a message asking for OCR first.
  Adding an OCR step to `ingestion.extract_pages` would lift this.
- **No authentication.** Anyone who can reach the API can see every thread. Put it behind a reverse proxy
  with auth, or add per-user ownership to `threads`, before exposing it beyond your machine.
- **Vector search needs the embedding model.** It is downloaded once (about 220 MB). Without it, or without `qdrant-client`,
  DocMind falls back to keyword search and keeps working.
- **Tables and multi-column layouts** are extracted as plain text in reading order; complex tables may lose
  their structure.
