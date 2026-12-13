import time
from typing import Protocol
from qdrant_client import QdrantClient, models
from .contract import Hit, SearchRequest, SearchResponse
from .filters import build_filter
from .interface import Retriever
 
MODEL_NAME = "google/embeddinggemma-300m"
QUERY_PREFIX = "task: search result | query: "
 
class Embedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...
 
class GemmaEmbedder:
    """Loads the model lazily, on the first query."""
    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self._model = None
    def embed_query(self, text: str) -> list[float]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model.encode(QUERY_PREFIX + text, normalize_embeddings=True).tolist()
 
class SemanticRetriever(Retriever):
    def __init__(
        self,
        client: QdrantClient,
        embedder: Embedder,
        collection: str = "jobs",
        hnsw_ef: int = 64,
        vector_name: str | None = "dense",):
        self.client = client
        self.embedder = embedder
        self.collection = collection
        self.hnsw_ef = hnsw_ef
        self.vector_name = vector_name
    def search(self, request: SearchRequest) -> SearchResponse:
        start = time.perf_counter()
        result = self.client.query_points(
            collection_name=self.collection,
            query=self.embedder.embed_query(request.query),
            using=self.vector_name,
            query_filter=build_filter(request.filters),
            limit=request.top_k,
            search_params=models.SearchParams(hnsw_ef=self.hnsw_ef),
            with_payload=True,)
        hits = [
            Hit(
                ad_id=str((p.payload or {}).get("document_id") or p.id),
                score=p.score,
                payload=p.payload or {},)
            for p in result.points]
        return SearchResponse(
            hits=hits,
            mode="semantic",
            took_ms=(time.perf_counter() - start) * 1000,)