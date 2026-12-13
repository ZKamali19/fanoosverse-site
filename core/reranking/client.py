"""
HTTP client for the external rerank API (core/reranking).

Sends the user query and a list of document texts to the provider and
returns (document_index, relevance_score) pairs sorted by score.
Handles timeouts, retries with exponential backoff and error
classification: "transient" errors are retried, "fatal" errors are not.
Uses only the standard library, so it adds no dependencies.

Assumed request body:  {"model", "query", "documents", "top_n"}
Assumed response body: {"results": [{"index": int, "relevance_score": float}]}
If the provider uses a different shape, only _parse() needs to change.
"""

import json
import socket
import time
import urllib.error
import urllib.request

from .config import RerankerConfig

TRANSIENT_STATUS = {408, 409, 425, 429}
MAX_WAIT_SECONDS = 30.0


class RerankError(Exception):
    """Failure of the rerank call. kind is "transient" or "fatal"."""

    def __init__(self, message, kind="transient", retry_after=None):
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after


def _retry_after(error):
    value = error.headers.get("Retry-After") if error.headers else None
    try:
        return float(value) if value else None
    except ValueError:
        return None


class RerankClient:
    """Thin client around the provider's rerank endpoint."""

    def __init__(self, config: RerankerConfig) -> None:
        self.config = config
        # Totals reported by the provider (AvalAI returns usage and cost).
        self.usage = {"calls": 0, "tokens": 0, "cost_usd": 0.0, "cost_irt": 0.0}

    def rerank(self, query, documents, top_n=None):
        """Return (index, score) pairs sorted from most to least relevant."""
        missing = self.config.missing()
        if missing:
            message = "Missing settings: " + ", ".join(missing)
            raise RerankError(message, "fatal")
        if not documents:
            return []

        payload = {
            "model": self.config.model,
            "query": query,
            "documents": documents,
        }
        if top_n:
            payload["top_n"] = top_n

        last_error = None
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            try:
                body = self._post_once(payload)
                pairs = self._parse(body, len(documents))
                self._record_usage(body)
                if not pairs:
                    raise RerankError("The API returned no results", "transient")
                return pairs
            except RerankError as err:
                if err.kind == "fatal":
                    raise
                last_error = err
                if attempt < attempts - 1:
                    default_wait = self.config.backoff_seconds * (2 ** attempt)
                    wait = err.retry_after or default_wait
                    time.sleep(min(wait, MAX_WAIT_SECONDS))
        raise last_error

    def _record_usage(self, body):
        """Add the usage and cost reported in a response (if any) to the totals."""
        self.usage["calls"] += 1
        if not isinstance(body, dict):
            return
        usage = body.get("usage") or {}
        cost = body.get("estimated_cost") or {}
        try:
            self.usage["tokens"] += int(
                usage.get("total_tokens", usage.get("prompt_tokens", 0)))
            # "unit" is assumed to be USD (matches the published rate), "irt" is toman.
            self.usage["cost_usd"] += float(cost.get("unit", 0))
            self.usage["cost_irt"] += float(cost.get("irt", 0))
        except (TypeError, ValueError, AttributeError):
            pass  # usage is informational; never fail a rerank because of it

    def _post_once(self, payload):
        url = self.config.base_url + self.config.endpoint_path
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + self.config.api_key,
        }
        request = urllib.request.Request(
            url, data=data, method="POST", headers=headers
        )
        try:
            timeout = self.config.timeout
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            text = err.read().decode("utf-8", errors="replace")[:300]
            transient = err.code in TRANSIENT_STATUS or err.code >= 500
            kind = "transient" if transient else "fatal"
            message = "HTTP " + str(err.code) + ": " + text
            raise RerankError(message, kind, _retry_after(err)) from err
        except (urllib.error.URLError, socket.timeout, TimeoutError,
                ConnectionError) as err:
            message = "Network error: " + type(err).__name__
            raise RerankError(message, "transient") from err
        except json.JSONDecodeError as err:
            raise RerankError("Response is not valid JSON", "transient") from err

    @staticmethod
    def _parse(body, document_count):
        items = None
        if isinstance(body, dict):
            items = body.get("results")
            if items is None:  # an empty list is a valid (empty) answer
                items = body.get("data")
        if not isinstance(items, list):
            message = "Unexpected response format: no results list"
            raise RerankError(message, "fatal")

        pairs = []
        for item in items:
            if not isinstance(item, dict):
                raise RerankError("Unexpected item format in results", "fatal")
            index = item.get("index")
            score = item.get("relevance_score", item.get("score"))
            valid_index = isinstance(index, int) and 0 <= index < document_count
            valid_score = isinstance(score, (int, float))
            if not (valid_index and valid_score):
                raise RerankError("Unexpected item format in results", "fatal")
            pairs.append((index, float(score)))
        pairs.sort(key=lambda pair: pair[1], reverse=True)
        return pairs
