"""Semantic search over the two vectors of the embedding service:
`structured` (role, skills, tools...) and `text` (the ad body).
The query is embedded once and searched in both; results are fused by weight."""

import time 
from qdrant_client import QdrantClient, models
from .contract import Hit, SearchRequest, SearchResponse
from .filters import build_filter
from .hybrid import weighted_fuse
from .interface import Retriever
from .semantic import Embedder
 
class MultiVectorSemanticRetriever(Retriever):
    def __init__(
        self,
        client: QdrantClient,
        embedder: Embedder,
        collection: str = "jobs",
        names: tuple[str, str] = ("structured", "text"),
        w_first: float = 0.5,):
        self.client = client
        self.embedder = embedder
        self.collection = collection
        self.names = names
        self.w_first = w_first
    def _query(self, vector: list[float], name: str, request: SearchRequest) -> list[Hit]:
        result = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            using=name,
            query_filter=build_filter(request.filters),
            limit=request.top_k,
            with_payload=True,)
        return [
            Hit(
                ad_id=str((p.payload or {}).get("document_id") or p.id),
                score=p.score,
                payload=p.payload or {},)
            for p in result.points]
    def search(self, request: SearchRequest) -> SearchResponse:
        start = time.perf_counter()
        vector = self.embedder.embed_query(request.query)
        first = self._query(vector, self.names[0], request)
        second = self._query(vector, self.names[1], request)
        fused = weighted_fuse(first, second, self.w_first)
        return SearchResponse(
            hits=fused[: request.top_k],
            mode="semantic",
            took_ms=(time.perf_counter() - start) * 1000,)