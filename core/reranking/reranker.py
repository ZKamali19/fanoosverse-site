"""
Main reranking logic (core/reranking).

Entry point for the RAG pipeline: takes the user query and the results of
the Retrieval service, asks the external rerank API for new relevance
scores, and returns the same ads in the new order. The ad id and the
original payload are copied unchanged.

The module is an OPTIONAL component and never interrupts the pipeline:
the original Retrieval order is returned (with fallback_used=True and a
fallback_reason) when
    - reranking is disabled (RERANKER_ENABLED is not true),
    - the external API fails (timeout, rate limit, bad key, ...),
    - the API answers with an empty or invalid result,
    - or anything unexpected happens inside the module.

Usage:
    from core.reranking.reranker import Reranker
    response = Reranker().rerank(RerankRequest(query=..., results=[...]))
"""

import logging
import time

from .client import RerankClient, RerankError
from .config import RerankerConfig
from .models import RerankedItem, RerankRequest, RerankResponse, RetrievedItem

logger = logging.getLogger("fanoos.reranking")

# Long texts cost more tokens and add little to ranking quality.
MAX_DOCUMENT_CHARS = 2000


def _value_to_text(value):
    """Turn a payload value (text, number or list) into plain text."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(part) for part in value if part is not None)
    return str(value).strip()


def build_document_text(item, text_fields):
    """Build the text that represents one ad for the reranker."""
    parts = []
    for name in text_fields:
        text = _value_to_text(item.payload.get(name))
        if text:
            parts.append(name + ": " + text)
    if not parts:
        # None of the configured fields exist: fall back to all text values.
        for name, value in item.payload.items():
            text = _value_to_text(value)
            if text:
                parts.append(name + ": " + text)
    return "\n".join(parts)[:MAX_DOCUMENT_CHARS]


class Reranker:
    """Reorders Retrieval results by true relevance to the query."""

    def __init__(self, config=None, client=None, fallback_on_error=True):
        self.config = config or RerankerConfig.from_env()
        self.client = client or RerankClient(self.config)
        self.fallback_on_error = fallback_on_error

    def rerank(self, request: RerankRequest) -> RerankResponse:
        started = time.perf_counter()
        top_in = request.top_n_input or self.config.top_n_input
        top_out = request.top_n_output or self.config.top_n_output

        candidates = request.results[:top_in]
        if not candidates:
            return RerankResponse(query=request.query, results=[],
                                  model=self.config.model)
        if not self.config.enabled:
            return self._fallback(request, candidates, top_out, started,
                                  "disabled")

        # Ads without any text cannot be scored (the API rejects empty texts):
        # they are not sent, and are appended after the scored ads.
        texts = [build_document_text(item, self.config.text_fields)
                 for item in candidates]
        usable = [(item, text) for item, text in zip(candidates, texts)
                  if text.strip()]
        skipped = [item for item, text in zip(candidates, texts)
                   if not text.strip()]
        if not usable:
            return self._fallback(request, candidates, top_out, started,
                                  "no_text")
        scored_candidates = [item for item, _ in usable]
        documents = [text for _, text in usable]

        try:
            pairs = self.client.rerank(request.query, documents, top_n=top_out)
            results = self._build_results(scored_candidates, pairs, top_out)
            for item in skipped:
                if len(results) >= top_out:
                    break
                results.append(RerankedItem(
                    id=item.id, rank=len(results) + 1, rerank_score=0.0,
                    retrieval_score=item.score, payload=item.payload))
        except RerankError as err:
            if not self.fallback_on_error:
                raise
            logger.error("Reranking failed (%s): %s", err.kind, err)
            return self._fallback(request, candidates, top_out, started,
                                  "api_error:" + err.kind)
        except Exception as err:  # a bug must never break the pipeline
            if not self.fallback_on_error:
                raise
            logger.exception("Unexpected error in reranking: %s", err)
            return self._fallback(request, candidates, top_out, started,
                                  "unexpected_error")

        if not results:
            logger.error("The rerank API returned no usable results")
            if not self.fallback_on_error:
                raise RerankError("The API returned no results", "transient")
            return self._fallback(request, candidates, top_out, started,
                                  "empty_results")

        return RerankResponse(
            query=request.query,
            results=results,
            model=self.config.model,
            latency_ms=self._elapsed_ms(started),
        )

    @staticmethod
    def _build_results(candidates, pairs, top_out):
        results = []
        seen = set()
        for index, score in pairs:
            if index in seen:
                continue
            seen.add(index)
            item = candidates[index]
            results.append(
                RerankedItem(
                    id=item.id,
                    rank=len(results) + 1,
                    rerank_score=score,
                    retrieval_score=item.score,
                    payload=item.payload,
                )
            )
            if len(results) >= top_out:
                break
        return results

    def _fallback(self, request, candidates, top_out, started, reason):
        results = [
            RerankedItem(
                id=item.id,
                rank=position + 1,
                rerank_score=item.score,
                retrieval_score=item.score,
                payload=item.payload,
            )
            for position, item in enumerate(candidates[:top_out])
        ]
        return RerankResponse(
            query=request.query,
            results=results,
            model=self.config.model,
            latency_ms=self._elapsed_ms(started),
            fallback_used=True,
            fallback_reason=reason,
        )

    @staticmethod
    def _elapsed_ms(started):
        return round((time.perf_counter() - started) * 1000, 1)


def _passthrough(query, results, top_n_output, reason):
    """Original order, in the standard output shape, for unusable input."""
    limit = top_n_output or RerankerConfig.from_env().top_n_output
    items = []
    for position, raw in enumerate(list(results or [])[:limit]):
        raw = raw if isinstance(raw, dict) else {}
        score = raw.get("score", 0.0)
        items.append({
            "id": raw.get("id", raw.get("point_id", raw.get("ad_id"))),
            "rank": position + 1,
            "rerank_score": score,
            "retrieval_score": score,
            "payload": raw.get("payload", {}),
        })
    return {"query": query, "results": items, "model": "", "latency_ms": 0.0,
            "fallback_used": True, "fallback_reason": reason}


def rerank_results(query, results, top_n_input=None, top_n_output=None):
    """Convenience function for the RAG pipeline.

    results is a list of dicts with the keys id (or point_id), score and
    payload (the standard Retrieval output). Returns a plain dict ready to be
    serialized. It never raises: on any problem the original order is returned
    with fallback_used=True.
    """
    try:
        request = RerankRequest(
            query=query,
            results=[RetrievedItem(**item) for item in results],
            top_n_input=top_n_input,
            top_n_output=top_n_output,
        )
    except Exception as err:
        logger.error("Reranking input is invalid: %s", err)
        return _passthrough(query, results, top_n_output, "invalid_input")
    try:
        return Reranker().rerank(request).model_dump()
    except Exception as err:
        logger.exception("Reranking could not run: %s", err)
        return _passthrough(query, results, top_n_output, "unexpected_error")
