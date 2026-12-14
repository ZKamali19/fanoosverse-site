"""QdrantRepository + collection management (merged).

Verifies/creates the collection with the exact layout core/retrieval
expects, and provides point-level operations. Never auto-deletes a
collection.
"""

from __future__ import annotations

"""Qdrant collection structure verification and creation.

The collection layout must stay compatible with ``core/retrieval``:

* Dense vectors ``structured`` and ``text``, each 4096-dim, cosine, on_disk=True.
* Sparse vector ``sparse`` with the IDF modifier (Qdrant applies IDF globally
  at query time; the document-length normalization is baked into each point's
  sparse weights by :mod:`core.vector_store.point_builder`).

If a collection already exists, :func:`verify_collection` checks that its
structure matches and reports mismatches. It NEVER modifies or deletes the
collection.
"""


from dataclasses import dataclass, field

try:
    from qdrant_client import models
except ImportError:  # pragma: no cover
    models = None  # type: ignore


EXPECTED_DENSE_VECTORS = {"structured", "text"}
EXPECTED_SPARSE_VECTORS = {"sparse"}


@dataclass
class CollectionReport:
    exists: bool
    ok: bool = True
    name: str = ""
    dense_vectors: dict[str, dict] = field(default_factory=dict)
    sparse_vectors: dict[str, dict] = field(default_factory=dict)
    points_count: int | None = None
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "exists": self.exists,
            "ok": self.ok,
            "name": self.name,
            "dense_vectors": self.dense_vectors,
            "sparse_vectors": self.sparse_vectors,
            "points_count": self.points_count,
            "problems": self.problems,
            "notes": self.notes,
        }


def _dense_params_as_dict(params) -> dict:
    if params is None:
        return {}
    return {
        "size": getattr(params, "size", None),
        "distance": str(getattr(params, "distance", "")),
        "on_disk": getattr(params, "on_disk", None),
    }


def verify_collection(client, collection: str) -> CollectionReport:
    """Inspect an existing collection without modifying it."""
    report = CollectionReport(exists=False, name=collection)
    try:
        exists = client.collection_exists(collection)
    except Exception as exc:  # noqa: BLE001
        report.ok = False
        report.problems.append(f"collection_exists check failed: {type(exc).__name__}")
        return report
    if not exists:
        report.notes.append("collection does not exist; use ensure_collection to create it.")
        return report
    report.exists = True
    try:
        info = client.get_collection(collection)
    except Exception as exc:  # noqa: BLE001
        report.ok = False
        report.problems.append(f"get_collection failed: {type(exc).__name__}")
        return report
    params = info.config.params
    vectors = params.vectors
    if isinstance(vectors, dict):
        for name, vp in vectors.items():
            report.dense_vectors[name] = _dense_params_as_dict(vp)
    else:
        # Single default vector (legacy layout) — incompatible.
        report.dense_vectors["__default__"] = _dense_params_as_dict(vectors)
    sparse = params.sparse_vectors or {}
    for name, sp in sparse.items():
        report.sparse_vectors[name] = {"modifier": str(getattr(sp, "modifier", ""))}
    # Checks
    have_dense = set(report.dense_vectors)
    have_sparse = set(report.sparse_vectors)
    missing_dense = EXPECTED_DENSE_VECTORS - have_dense
    if missing_dense:
        report.problems.append(f"missing dense vector(s): {sorted(missing_dense)}")
    extra_dense = have_dense - EXPECTED_DENSE_VECTORS - {"__default__"}
    if extra_dense:
        report.problems.append(f"unexpected dense vector(s): {sorted(extra_dense)}")
    if "sparse" not in have_sparse:
        report.problems.append("missing sparse vector 'sparse'")
    # Dimension check
    for name in EXPECTED_DENSE_VECTORS:
        if name in report.dense_vectors:
            size = report.dense_vectors[name].get("size")
            if size is None:
                report.problems.append(f"vector '{name}' has no size (legacy/unknown)")
    try:
        report.points_count = client.count(collection, exact=True).count
    except Exception:
        # count may fail in some local modes; non-fatal
        report.notes.append("points_count unavailable")
    report.ok = not report.problems
    return report


def ensure_collection(client, collection: str, *, dimension: int = 4096,
                      on_disk: bool = True) -> CollectionReport:
    """Create the collection if it does NOT exist; otherwise just verify.

    The vector config matches ``core/retrieval/load_vectors.load`` exactly so
    ``core/retrieval/service.create_service`` keeps working against it.
    """
    if models is None:  # pragma: no cover
        raise RuntimeError("qdrant-client is not installed.")
    report = verify_collection(client, collection)
    if report.exists:
        return report
    # Create with the canonical layout.
    vectors_config = {
        name: models.VectorParams(size=dimension, distance=models.Distance.COSINE, on_disk=on_disk)
        for name in EXPECTED_DENSE_VECTORS
    }
    sparse_vectors_config = {
        "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
    }
    client.create_collection(
        collection_name=collection,
        vectors_config=vectors_config,
        sparse_vectors_config=sparse_vectors_config,
    )
    # Reuse the retrieval module's payload index definitions (single source of truth).
    try:
        from core.retrieval.service import create_payload_indexes
    except ImportError:
        try:
            from retrieval.service import create_payload_indexes  # type: ignore
        except ImportError:
            create_payload_indexes = None  # type: ignore
    if create_payload_indexes is not None:
        try:
            create_payload_indexes(client, collection)
        except Exception as exc:  # noqa: BLE001
            report.notes.append(f"create_payload_indexes failed: {type(exc).__name__}")
    # Re-verify
    return verify_collection(client, collection)

# ---------------------------------------------------------------------------
# repository
# ---------------------------------------------------------------------------

"""QdrantRepository: point-level operations on the Fanoos collection.

Every method wraps Qdrant calls with retry-on-transient-error. The repository
never deletes a collection and never creates one (those live in
:mod:`collection` and the :class:`VectorStoreManager`). It only does what its
name says: upsert / update payload / delete points / retrieve / count / health.
"""


import logging
from typing import Any, Iterable

from .contracts import RetryableError, retry

try:
    from qdrant_client import models
except ImportError:  # pragma: no cover
    models = None  # type: ignore

log = logging.getLogger(__name__)


class QdrantRepository:
    def __init__(self, settings: Any, *, client: Any = None) -> None:
        self._settings = settings
        self._collection = settings.qdrant_collection
        self._client = client or self._build_client(settings)

    @staticmethod
    def _build_client(settings: Any) -> Any:
        try:
            from qdrant_client import QdrantClient
        except ImportError:  # pragma: no cover
            raise RuntimeError("qdrant-client is not installed.")
        if settings.qdrant_url:
            return QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
                timeout=settings.qdrant_timeout,
            )
        # Local in-memory mode for development / tests. NEVER used in production
        # (settings.validate() enforces QDRANT_URL in production).
        return QdrantClient(location=":memory:")

    @property
    def client(self) -> Any:
        return self._client

    @property
    def collection(self) -> str:
        return self._collection

    # ----- health / structure -----
    def health(self) -> dict[str, Any]:
        try:
            # A cheap call that proves the client can talk to the server.
            cols = self._client.get_collections().collections
            names = {c.name for c in cols}
            exists = self._collection in names
            report = {"ok": True, "reachable": True, "collection_exists": exists}
            if exists:
                rep = verify_collection(self._client, self._collection)
                report["collection_ok"] = rep.ok
                report["collection_problems"] = rep.problems
                report["points_count"] = rep.points_count
            return report
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reachable": False, "error": type(exc).__name__}

    def verify_collection(self) -> dict[str, Any]:
        return verify_collection(self._client, self._collection).to_dict()

    def count(self) -> int:
        @retry(max_attempts=self._settings.retry_max_attempts,
               backoff_base=self._settings.retry_backoff_base,
               backoff_max=self._settings.retry_backoff_max)
        def _do() -> int:
            try:
                return int(self._client.count(self._collection, exact=True).count)
            except Exception as exc:  # noqa: BLE001
                raise RetryableError(str(exc)) from exc
        return _do()

    def list_point_ids(self, batch_size: int = 1000) -> set[str]:
        """Scroll all point ids (UUIDs) in the collection. Used by reconciliation."""
        ids: set[str] = set()
        @retry(max_attempts=self._settings.retry_max_attempts,
               backoff_base=self._settings.retry_backoff_base,
               backoff_max=self._settings.retry_backoff_max)
        def _do() -> None:
            offset = None
            while True:
                points, offset = self._client.scroll(
                    collection_name=self._collection,
                    limit=batch_size,
                    offset=offset,
                    with_payload=False,
                    with_vectors=False,
                )
                if not points:
                    return
                for p in points:
                    ids.add(str(p.id))
                if offset is None:
                    return
        _do()
        return ids

    def list_point_payloads(self, batch_size: int = 1000) -> dict[str, dict]:
        """Return {point_id: payload} for every point. Used by reconciliation."""
        out: dict[str, dict] = {}
        @retry(max_attempts=self._settings.retry_max_attempts,
               backoff_base=self._settings.retry_backoff_base,
               backoff_max=self._settings.retry_backoff_max)
        def _do() -> None:
            offset = None
            while True:
                points, offset = self._client.scroll(
                    collection_name=self._collection,
                    limit=batch_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                if not points:
                    return
                for p in points:
                    out[str(p.id)] = p.payload or {}
                if offset is None:
                    return
        _do()
        return out

    # ----- write operations -----
    def upsert_points(self, points: list[Any]) -> None:
        if not points:
            return

        @retry(max_attempts=self._settings.retry_max_attempts,
               backoff_base=self._settings.retry_backoff_base,
               backoff_max=self._settings.retry_backoff_max)
        def _do() -> None:
            try:
                self._client.upsert(collection_name=self._collection, points=points)
            except Exception as exc:  # noqa: BLE001
                raise RetryableError(str(exc)) from exc
        _do()

    def update_payload(self, point_id: str, payload: dict[str, Any]) -> None:
        @retry(max_attempts=self._settings.retry_max_attempts,
               backoff_base=self._settings.retry_backoff_base,
               backoff_max=self._settings.retry_backoff_max)
        def _do() -> None:
            try:
                self._client.set_payload(
                    collection_name=self._collection,
                    payload=payload,
                    points=[point_id],
                )
            except Exception as exc:  # noqa: BLE001
                raise RetryableError(str(exc)) from exc
        _do()

    def delete_points(self, point_ids: Iterable[str]) -> None:
        ids = list(point_ids)
        if not ids:
            return
        @retry(max_attempts=self._settings.retry_max_attempts,
               backoff_base=self._settings.retry_backoff_base,
               backoff_max=self._settings.retry_backoff_max)
        def _do() -> None:
            try:
                self._client.delete(
                    collection_name=self._collection,
                    points_selector=models.PointIdsList(points=ids),
                )
            except Exception as exc:  # noqa: BLE001
                raise RetryableError(str(exc)) from exc
        _do()

    # ----- read operations -----
    def get_point_payload(self, point_id: str) -> dict[str, Any] | None:
        try:
            points = self._client.retrieve(
                collection_name=self._collection, ids=[point_id], with_payload=True,
                with_vectors=False,
            )
            if not points:
                return None
            return points[0].payload or {}
        except Exception:  # noqa: BLE001
            return None

    def retrieve_payloads(self, point_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Batch fetch payloads keyed by point id."""
        if not point_ids:
            return {}
        try:
            points = self._client.retrieve(
                collection_name=self._collection, ids=point_ids, with_payload=True,
                with_vectors=False,
            )
            return {str(p.id): (p.payload or {}) for p in points}
        except Exception:  # noqa: BLE001
            return {}

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:  # noqa: BLE001
            pass