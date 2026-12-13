"""Single entry point of the Retrieval service for the rest of Core.
    from retrieval.service import create_service
    service = create_service()          
    # create once, reuse
    response = service.search(SearchRequest(query="nlp engineer"))
Env: QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION (without a URL: ./qdrant_local)
Smoke test from core/:  python -m retrieval.service "nlp engineer"""

import os
import sys 
from qdrant_client import QdrantClient, models
from .contract import SearchRequest, SearchResponse
from .hybrid import HybridRetriever
from .interface import Retriever
from .lexical import LexicalRetriever
from .multivector import MultiVectorSemanticRetriever
from .semantic import Embedder, SemanticRetriever
 
def vector_names(client: QdrantClient, collection: str) -> set[str]:
    vectors = client.get_collection(collection).config.params.vectors
    return set(vectors) if isinstance(vectors, dict) else set()
 
def default_embedder(client: QdrantClient, collection: str = "jobs") -> Embedder:
 
    """Query embedder that matches the collection (same model as the documents)."""
 
    if {"structured", "text"} <= vector_names(client, collection):
        from .api_embedder import ApiEmbedder  # Qwen3 API, 4096 dims
        return ApiEmbedder()
    raise RuntimeError(
        f"collection '{collection}' does not have the `structured` + `text` vectors. "
        "Load it with retrieval.load_vectors (the local Gemma model is not used here).")
 
def build_semantic(client: QdrantClient, embedder: Embedder, collection: str = "jobs"):
    """Semantic retriever for either layout: `dense`, or `structured` + `text`."""
    if {"structured", "text"} <= vector_names(client, collection):
        return MultiVectorSemanticRetriever(client, embedder, collection)
    return SemanticRetriever(client, embedder, collection)
 
class RetrievalService(Retriever):
    def __init__(self, client: QdrantClient, embedder: Embedder, collection: str = "jobs"):
        semantic = build_semantic(client, embedder, collection)
        lexical = LexicalRetriever(client, collection)
        self._retrievers = {
            "semantic": semantic,
            "lexical": lexical,
            "hybrid": HybridRetriever(semantic, lexical, fusion="weighted", w_semantic=0.6),}
    def search(self, request: SearchRequest) -> SearchResponse:
        return self._retrievers[request.mode].search(request)
 
def create_service(embedder: Embedder | None = None) -> RetrievalService:
    url = os.getenv("QDRANT_URL")
    collection = os.getenv("QDRANT_COLLECTION", "jobs")
    client = (QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY")) if url
              else QdrantClient(path="./qdrant_local"))
    return RetrievalService(client, embedder or default_embedder(client, collection),
                            collection)
 
def create_payload_indexes(client: QdrantClient, collection: str = "jobs") -> None:
    """Run once on a real Qdrant server (no effect in local mode)."""
    schema = models.PayloadSchemaType
    fields = {name: schema.KEYWORD for name in
              ("location", "domain", "seniority", "work_mode", "employment_type")}
    fields.update(salary_min=schema.INTEGER, experience_years_min=schema.INTEGER,
                  collected_at=schema.DATETIME, is_expired=schema.BOOL)
    for name, kind in fields.items():
        client.create_payload_index(collection, field_name=name, field_schema=kind)
 
if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "nlp engineer"
    for hit in create_service().search(SearchRequest(query=query, top_k=5)).hits:
        print(f"{hit.score:.3f}  {hit.ad_id}  {hit.payload.get('role_normalized')}")