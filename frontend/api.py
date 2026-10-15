"""Thin HTTP client for the DocMind API (the UI never touches the database directly)."""

from __future__ import annotations

import json
from typing import Any, Iterator

import httpx


class ApiError(Exception):
    """An error with a message that is safe to show to the user."""


class DocMindClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, timeout=httpx.Timeout(60.0, connect=5.0))

    # ------------------------------------------------------------------ plumbing
    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            res = self._http.request(method, path, **kwargs)
        except httpx.ConnectError as exc:
            raise ApiError(f"Can't reach the DocMind API at {self.base_url}. Is it running?") from exc
        except httpx.TimeoutException as exc:
            raise ApiError("The API took too long to respond.") from exc
        if res.status_code >= 400:
            raise ApiError(self._detail(res))
        if res.status_code == 204 or not res.content:
            return None
        if "json" in res.headers.get("content-type", ""):
            return res.json()
        return res.text

    @staticmethod
    def _detail(res: httpx.Response) -> str:
        try:
            detail = res.json().get("detail")
            if isinstance(detail, list):  # pydantic validation errors
                return "; ".join(str(d.get("msg", d)) for d in detail)
            if detail:
                return str(detail)
        except Exception:
            pass
        return f"The API returned an error ({res.status_code})."

    # ------------------------------------------------------------------- system
    def health(self) -> dict[str, Any] | None:
        try:
            return self._request("GET", "/health")
        except ApiError:
            return None

    # ------------------------------------------------------------------ threads
    def create_thread(self, title: str | None = None) -> dict[str, Any]:
        return self._request("POST", "/threads", json={"title": title})

    def list_threads(self) -> list[dict[str, Any]]:
        return self._request("GET", "/threads")

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        try:
            return self._request("GET", f"/threads/{thread_id}")
        except ApiError as exc:
            if "not found" in str(exc).lower():
                return None
            raise

    def rename_thread(self, thread_id: str, title: str) -> dict[str, Any]:
        return self._request("PATCH", f"/threads/{thread_id}", json={"title": title})

    def delete_thread(self, thread_id: str) -> None:
        self._request("DELETE", f"/threads/{thread_id}")

    def export_thread(self, thread_id: str) -> str:
        return self._request("GET", f"/threads/{thread_id}/export")

    # ---------------------------------------------------------------- documents
    def upload_document(self, thread_id: str, filename: str, data: bytes) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/threads/{thread_id}/documents",
            files={"file": (filename, data, "application/pdf")},
            timeout=httpx.Timeout(300.0, connect=5.0),
        )

    def delete_document(self, thread_id: str, document_id: str) -> None:
        self._request("DELETE", f"/threads/{thread_id}/documents/{document_id}")

    # ----------------------------------------------------------------- messages
    def list_messages(self, thread_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/threads/{thread_id}/messages")

    def chat_stream(self, thread_id: str, message: str) -> Iterator[dict[str, Any]]:
        """Yield server-sent events (dicts with a ``type`` key) until the answer is saved."""
        try:
            with self._http.stream(
                "POST",
                f"/threads/{thread_id}/chat/stream",
                json={"message": message},
                timeout=httpx.Timeout(300.0, connect=5.0),
            ) as res:
                if res.status_code >= 400:
                    res.read()
                    raise ApiError(self._detail(res))
                for line in res.iter_lines():
                    if line.startswith("data: "):
                        yield json.loads(line[6:])
        except httpx.ConnectError as exc:
            raise ApiError(f"Can't reach the DocMind API at {self.base_url}. Is it running?") from exc
        except httpx.TimeoutException as exc:
            raise ApiError("The answer took too long. Try again, or ask something narrower.") from exc
        except httpx.RemoteProtocolError as exc:
            raise ApiError("The connection to the API dropped before the answer finished.") from exc
