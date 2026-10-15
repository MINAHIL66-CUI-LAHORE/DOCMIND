"""Runtime settings, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


# provider -> (base URL, default model, env var holding its key). Models can always be overridden
# with LLM_MODEL; free-tier availability changes, so check the provider's own pages.
PROVIDERS: dict[str, tuple[str, str, str | None]] = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3.8-flash", "GEMINI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-20b", "GROQ_API_KEY"),
    "ollama": ("http://localhost:11434/v1", "llama3.1", None),
    "openrouter": ("https://openrouter.ai/api/v1", "", "OPENROUTER_API_KEY"),
    "custom": ("", "", "LLM_API_KEY"),
}


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def _embedding_model(raw: str) -> str:
    """DOCMIND_EMBEDDINGS: unset/"auto" = default model, "off" = disabled, anything else = a model name."""
    value = raw.strip()
    if value.lower() in ("off", "none", "false", "0", "no"):
        return ""
    return DEFAULT_EMBEDDING_MODEL if value.lower() in ("", "auto", "on", "true", "1", "yes") else value


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str | None = None
    model: str = "claude-sonnet-5-5"

    # Which brain answers questions: "anthropic", one of PROVIDERS, or "none" (search-only mode).
    provider: str = "none"
    llm_api_key: str | None = None
    llm_base_url: str = ""
    llm_model: str = ""
    # Embedding model for meaning-based search ("" = keyword search only). Set by DOCMIND_EMBEDDINGS.
    embedding_model: str = ""
    data_dir: Path = Path("data")
    # Qdrant vector database: a server URL (docker-compose sets it), or "" to use an embedded copy in data_dir.
    qdrant_url: str = ""
    qdrant_api_key: str = ""

    max_upload_mb: int = 25
    max_pages: int = 800

    chunk_size: int = 1000  # target characters per passage
    chunk_overlap: int = 150  # characters shared between neighbouring passages
    search_top_k: int = 6

    history_messages: int = 14  # prior messages sent to the model for context
    max_tool_rounds: int = 8
    max_tokens: int = 2048

    cors_origins: tuple[str, ...] = ("*",)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "docmind.sqlite3"

    @property
    def qdrant_path(self) -> Path:
        """Folder used by embedded Qdrant when no QDRANT_URL server is configured."""
        return self.data_dir / "qdrant"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @classmethod
    def from_env(cls) -> "Settings":
        key = os.getenv("ANTHROPIC_API_KEY", "").strip() or None
        origins = os.getenv("DOCMIND_CORS_ORIGINS", "*")

        def env(name: str) -> str:
            return os.getenv(name, "").strip()

        provider = env("DOCMIND_PROVIDER").lower()
        if not provider:  # pick whichever key is present
            if key:
                provider = "anthropic"
            else:
                provider = next(
                    (name for name, (_, _, var) in PROVIDERS.items() if var and name != "custom" and env(var)), "none"
                )
        base_url, default_model, key_var = PROVIDERS.get(provider, ("", "", None))
        llm_key = env("LLM_API_KEY") or (env(key_var) if key_var else "") or None
        if provider == "ollama":
            llm_key = llm_key or "ollama"  # the local server ignores it, the client wants a value

        # Free tiers allow few tokens per minute, so send less text per question.
        tight = provider in ("groq",)
        return cls(
            anthropic_api_key=key,
            provider=provider,
            llm_api_key=llm_key,
            llm_base_url=env("LLM_BASE_URL") or base_url,
            llm_model=env("LLM_MODEL") or default_model,
            model=os.getenv("ANTHROPIC_MODEL", "").strip() or cls.model,
            embedding_model=_embedding_model(os.getenv("DOCMIND_EMBEDDINGS", "auto")),
            data_dir=Path(os.getenv("DOCMIND_DATA_DIR", "data")),
            qdrant_url=env("QDRANT_URL"),
            qdrant_api_key=env("QDRANT_API_KEY"),
            max_upload_mb=_int("DOCMIND_MAX_UPLOAD_MB", cls.max_upload_mb),
            max_pages=_int("DOCMIND_MAX_PAGES", cls.max_pages),
            chunk_size=_int("DOCMIND_CHUNK_SIZE", cls.chunk_size),
            chunk_overlap=_int("DOCMIND_CHUNK_OVERLAP", cls.chunk_overlap),
            search_top_k=_int("DOCMIND_TOP_K", 4 if tight else cls.search_top_k),
            history_messages=_int("DOCMIND_HISTORY_MESSAGES", 8 if tight else cls.history_messages),
            max_tool_rounds=_int("DOCMIND_MAX_TOOL_ROUNDS", 5 if tight else cls.max_tool_rounds),
            max_tokens=_int("DOCMIND_MAX_TOKENS", cls.max_tokens),
            cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()) or ("*",),
        )
