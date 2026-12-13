"""HTTP client for the embedding API: timeout, retry, rate limit."""

import logging
import random
import time
from dataclasses import dataclass

import requests

from .settings import Settings

log = logging.getLogger(__name__)

# Temporary failures worth retrying; other statuses fail at once.
RETRY_STATUS = {429, 500, 502, 503, 504}


class EmbeddingError(Exception):
    """Embedding failed for good (after retries or a non-retryable error)."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class EmbeddingResult:
    vectors: list[list[float]]
    prompt_tokens: int
    total_tokens: int


class EmbeddingClient:
    def __init__(self, settings: Settings, session=None, sleep=time.sleep):
        self.settings = settings
        self.session = session or requests.Session()
        self._sleep = sleep
        self._last_request = 0.0
        self._min_interval = 60.0 / settings.max_requests_per_minute

    def embed(self, texts: list[str]) -> EmbeddingResult:
        """Embed texts in one request; returns vectors in input order."""
        if not texts:
            raise ValueError("texts is empty")
        for i, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"text at index {i} is empty")

        s = self.settings
        payload = {"model": s.model, "input": texts}
        headers = {"Authorization": f"Bearer {s.api_key}"}

        for attempt in range(1, s.max_attempts + 1):
            self._throttle()
            try:
                resp = self.session.post(
                    s.url, json=payload, headers=headers, timeout=s.timeout_seconds
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                reason = type(exc).__name__
                wait = self._backoff(attempt)
            else:
                if resp.status_code == 200:
                    return self._parse(resp, len(texts))
                if resp.status_code not in RETRY_STATUS:
                    raise EmbeddingError(
                        f"HTTP {resp.status_code}: {self._error_message(resp)}",
                        resp.status_code,
                    )
                reason = f"HTTP {resp.status_code}"
                retry_after = self._retry_after(resp)
                wait = retry_after if retry_after is not None else self._backoff(attempt)

            if attempt == s.max_attempts:
                raise EmbeddingError(f"failed after {attempt} attempts: {reason}")
            log.warning("%s, retry %d/%d in %.1fs", reason, attempt, s.max_attempts - 1, wait)
            self._sleep(wait)

        raise EmbeddingError("no attempts made (max_attempts < 1)")

    def _throttle(self) -> None:
        wait = self._last_request + self._min_interval - time.monotonic()
        if wait > 0:
            self._sleep(wait)
        self._last_request = time.monotonic()

    def _backoff(self, attempt: int) -> float:
        s = self.settings
        wait = min(s.backoff_base_seconds * 2 ** (attempt - 1), s.backoff_max_seconds)
        return wait + random.uniform(0, wait * 0.1)

    def _retry_after(self, resp) -> float | None:
        raw = resp.headers.get("Retry-After")
        try:
            return min(float(raw), self.settings.backoff_max_seconds)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _error_message(resp) -> str:
        try:
            return str(resp.json()["error"]["message"])
        except (ValueError, KeyError, TypeError):
            return resp.text[:200]

    def _parse(self, resp, expected: int) -> EmbeddingResult:
        try:
            body = resp.json()
            items = body["data"]
            if all("index" in d for d in items):  # keep input order
                items = sorted(items, key=lambda d: d["index"])
            vectors = [d["embedding"] for d in items]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingError(f"unexpected response format: {exc!r}") from exc

        if len(vectors) != expected:
            raise EmbeddingError(f"got {len(vectors)} vectors for {expected} texts")
        dim = self.settings.dimension
        for i, vec in enumerate(vectors):
            if len(vec) != dim:
                raise EmbeddingError(f"vector {i} has dim {len(vec)}, expected {dim}")

        usage = body.get("usage") or {}
        return EmbeddingResult(
            vectors=vectors,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            total_tokens=int(usage.get("total_tokens", 0)),
        )
