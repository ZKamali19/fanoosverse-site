import os

from core.rag.retriever_client import RetrievalError, RetrievedAd


def _load_retrieval():
    # core/retrieval is written by another teammate, so it is imported only when needed
    try:
        from core.retrieval.contract import SearchRequest
        from core.retrieval.service import create_service
    except ImportError:
        from retrieval.contract import SearchRequest
        from retrieval.service import create_service
    return create_service, SearchRequest


def _text(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(v) for v in value if v is not None)
    return str(value).strip()


def hit_to_ad(hit):
    p = hit.payload or {}
    return RetrievedAd(
        document_id=str(hit.ad_id),
        role_title=_text(p.get("role_title") or p.get("role_normalized")) or None,
        text=_text(p.get("text")),
        url=_text(p.get("url")) or None,
        score=float(hit.score),
        organization=_text(p.get("organization")) or None,
        location=_text(p.get("location")) or None,
    )


class RetrievalAdapter:
    def __init__(self, service=None, request_cls=None):
        self.service = service
        self.request_cls = request_cls

    def _prepare(self):
        if self.service is None:
            create_service, request_cls = _load_retrieval()
            self.service = create_service()  # created once and reused
            self.request_cls = request_cls

    def _run(self, query, top_k, mode):
        request = self.request_cls(query=query, mode=mode, top_k=top_k)
        response = self.service.search(request)
        return [hit_to_ad(h) for h in response.hits]

    def search(self, query, top_k):
        mode = os.getenv("RAG_RETRIEVAL_MODE", "hybrid")
        try:
            self._prepare()
            try:
                return self._run(query, top_k, mode)
            except Exception:
                if mode == "lexical":
                    raise
                # lexical search does not need the embedding API
                return self._run(query, top_k, "lexical")
        except Exception as e:
            raise RetrievalError(f"{type(e).__name__}: {e}") from e
