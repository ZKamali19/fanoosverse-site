"""Embedding adapter: reuse ``core/embedding`` without duplicating logic.

This module is a thin coordinator. The actual embedding HTTP client, the
``point_id_for`` UUID5 derivation, the ``build_embedding_hash`` change-detection
hash, and the ``structured`` / ``text`` text builders all come from the existing
``core/embedding`` module. Nothing here re-implements them.

Dependencies are injectable so tests can pass fakes without touching the real
HTTP API.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Protocol

from .contracts import PointRecord
from .contracts import RetryableError, retry

log = logging.getLogger(__name__)


class EmbeddingClientProtocol(Protocol):
    def embed(self, texts: list[str]) -> Any: ...  # returns EmbeddingResult


class EmbeddingFunctions(Protocol):
    point_id_for: Callable[[str], str]
    build_embedding_hash: Callable[[dict], str]
    build_structured_text: Callable[[dict], str]
    build_full_text: Callable[[dict], str]


def _load_default_functions() -> EmbeddingFunctions:
    """Lazily import the real functions from core.embedding (or embedding)."""
    import importlib
    try:
        svc = importlib.import_module("core.embedding.service")
        tb = importlib.import_module("core.embedding.text_builder")
    except ImportError:
        svc = importlib.import_module("embedding.service")
        tb = importlib.import_module("embedding.text_builder")
    return _FunctionsBundle(
        point_id_for=svc.point_id_for,
        build_embedding_hash=tb.build_embedding_hash,
        build_structured_text=tb.build_structured_text,
        build_full_text=tb.build_full_text,
    )


class _FunctionsBundle:
    def __init__(self, *, point_id_for, build_embedding_hash, build_structured_text,
                 build_full_text) -> None:
        self.point_id_for = point_id_for
        self.build_embedding_hash = build_embedding_hash
        self.build_structured_text = build_structured_text
        self.build_full_text = build_full_text


class EmbeddingAdapter:
    """Build texts, call the embedding API, and assemble PointRecords.

    The adapter preserves the EXACT contract of ``core/embedding/service.py``:
    texts are sent as an interleaved list ``[structured, text, structured, text,
    ...]`` per ad, and the returned flat vector list is split back into per-ad
    ``(structured, text)`` pairs. ``batch_size`` here is the number of ADS per
    embedding request (so the texts-per-request is ``2 * batch_size``), matching
    ``EmbeddingService.ads_per_request``.
    """

    def __init__(
        self,
        settings: Any,
        *,
        client: EmbeddingClientProtocol | None = None,
        functions: EmbeddingFunctions | None = None,
    ) -> None:
        self._settings = settings
        self._client = client
        self._functions: Any = functions

    @property
    def functions(self) -> EmbeddingFunctions:
        if self._functions is None:
            self._functions = _load_default_functions()
        return self._functions  # type: ignore[return-value]

    @property
    def client(self) -> EmbeddingClientProtocol:
        if self._client is None:
            self._client = self._load_default_client()
        return self._client  # type: ignore[return-value]

    def _load_default_client(self) -> EmbeddingClientProtocol:
        import importlib
        try:
            settings_mod = importlib.import_module("core.embedding.settings")
            client_mod = importlib.import_module("core.embedding.client")
        except ImportError:
            settings_mod = importlib.import_module("embedding.settings")
            client_mod = importlib.import_module("embedding.client")
        return client_mod.EmbeddingClient(settings_mod.load_settings())

    # ----- public API -----
    def point_id_for(self, document_id: str) -> str:
        return self.functions.point_id_for(document_id)

    def embedding_hash(self, ad: dict) -> str:
        return self.functions.build_embedding_hash(ad)

    def structured_text(self, ad: dict) -> str:
        return self.functions.build_structured_text(ad)

    def full_text(self, ad: dict) -> str:
        return self.functions.build_full_text(ad)

    def embed_ads(self, ads: list[dict]) -> list[tuple[list[float], list[float]]]:
        """Embed a batch of ads and return per-ad (structured_vector, text_vector).

        The texts list is interleaved exactly as ``core/embedding/service.py``
        builds it: ``[structured_0, text_0, structured_1, text_1, ...]``.
        """
        if not ads:
            return []
        texts: list[str] = []
        for ad in ads:
            texts.append(self.structured_text(ad))
            texts.append(self.full_text(ad))

        @retry(max_attempts=self._settings.retry_max_attempts,
               backoff_base=self._settings.retry_backoff_base,
               backoff_max=self._settings.retry_backoff_max)
        def _do() -> list[list[float]]:
            try:
                result = self.client.embed(texts)
                return result.vectors
            except Exception as exc:  # noqa: BLE001
                # EmbeddingError carries status_code; retry decorator handles it.
                raise RetryableError(str(exc)) from exc

        vectors = _do()
        if len(vectors) != len(texts):
            raise RetryableError(
                f"embedding API returned {len(vectors)} vectors for {len(texts)} texts"
            )
        pairs: list[tuple[list[float], list[float]]] = []
        for i in range(len(ads)):
            structured = vectors[i * 2]
            text = vectors[i * 2 + 1]
            pairs.append((structured, text))
        return pairs

    def build_point_records(self, ads: list[dict]) -> list[PointRecord]:
        """Embed ads and wrap them as PointRecords (no sparse vector yet)."""
        pairs = self.embed_ads(ads)
        records: list[PointRecord] = []
        for ad, (structured, text) in zip(ads, pairs):
            records.append(PointRecord(
                point_id=self.point_id_for(ad["document_id"]),
                document_id=ad["document_id"],
                embedding_hash=self.embedding_hash(ad),
                structured_vector=structured,
                text_vector=text,
                payload=ad,
            ))
        return records

# ---------------------------------------------------------------------------
# PointBuilder (folded from point_builder.py — reuses core/retrieval/lexical)
# ---------------------------------------------------------------------------
"""Point builder: assemble the final Qdrant PointStruct.

The dense vectors (``structured``, ``text``) come from the embedding adapter.
The sparse (BM25) vector comes from ``core/retrieval/lexical.py`` — specifically
``document_text(payload)`` (which fields participate in the lexical index) and
``doc_sparse(text, avgdl)`` (BM25 term weights with document-length
normalization). Nothing here re-implements BM25.

``avgdl`` handling
------------------

The BM25 sparse weight of a document depends on the corpus mean document length
(``avgdl``). In the existing ``load_vectors`` full-load path, ``avgdl`` is
recomputed over the entire JSONL on every run. For incremental syncs we cannot
afford that, so the persisted ``avgdl`` from the last full sync / rebuild is
used for new points. This introduces a small normalization drift for the new
points but keeps them consistent with existing ones (IDF is global, computed by
Qdrant at query time). A full ``rebuild_sparse`` recomputes ``avgdl`` from the
current corpus and rewrites every point's sparse vector.

The ``embedding_hash`` is stored in the payload so that incremental syncs can
detect whether the embedding-relevant fields changed without re-embedding. This
is an additive field and does not break the retrieval ``Hit.payload`` contract.
"""


from typing import Any, Callable, Protocol


class SparseFunctions(Protocol):
    doc_sparse: Callable[[str, float], Any]
    document_text: Callable[[dict], str]


def _load_default_sparse_functions() -> SparseFunctions:
    import importlib
    try:
        lex = importlib.import_module("core.retrieval.lexical")
    except ImportError:
        lex = importlib.import_module("retrieval.lexical")
    return _SparseBundle(doc_sparse=lex.doc_sparse, document_text=lex.document_text)


class _SparseBundle:
    def __init__(self, *, doc_sparse, document_text) -> None:
        self.doc_sparse = doc_sparse
        self.document_text = document_text


class PointBuilder:
    def __init__(self, *, sparse_functions: SparseFunctions | None = None) -> None:
        self._sparse: Any = sparse_functions

    @property
    def sparse_functions(self) -> SparseFunctions:
        if self._sparse is None:
            self._sparse = _load_default_sparse_functions()
        return self._sparse  # type: ignore[return-value]

    def build_point(self, record, avgdl: float):
        """Build a Qdrant PointStruct from a PointRecord and the current avgdl.

        ``record`` is a :class:`~core.vector_store.contracts.PointRecord`.
        Returns a ``qdrant_client.models.PointStruct``.
        """
        try:
            from qdrant_client import models
        except ImportError:  # pragma: no cover
            raise RuntimeError("qdrant-client is not installed.")
        doc_text = self.sparse_functions.document_text(record.payload)
        sparse = self.sparse_functions.doc_sparse(doc_text, avgdl)
        # Store embedding_hash in the payload so incremental sync can compare.
        payload = dict(record.payload)
        payload["embedding_hash"] = record.embedding_hash
        return models.PointStruct(
            id=record.point_id,
            vector={
                "structured": record.structured_vector,
                "text": record.text_vector,
                "sparse": sparse,
            },
            payload=payload,
        )

    def build_payload_only(self, record, avgdl: float):
        """Return (point_id, sparse, payload) for a payload-only update.

        Used when only non-embedding fields changed: we still need to recompute
        the sparse vector (because ``document_text`` may include fields like
        ``role_normalized`` / ``text`` that could change), but the dense vectors
        are reused.
        """
        doc_text = self.sparse_functions.document_text(record.payload)
        sparse = self.sparse_functions.doc_sparse(doc_text, avgdl)
        payload = dict(record.payload)
        payload["embedding_hash"] = record.embedding_hash
        try:
            from qdrant_client import models
        except ImportError:  # pragma: no cover
            raise RuntimeError("qdrant-client is not installed.")
        return record.point_id, sparse, payload
