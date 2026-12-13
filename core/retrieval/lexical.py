import re
import time
import zlib
from collections import Counter
from qdrant_client import QdrantClient, models
from .contract import Hit, SearchRequest, SearchResponse
from .filters import build_filter
from .interface import Retriever
 
K1 = 1.2
B = 0.75
 
_CHAR_MAP = str.maketrans(
    {"ي": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه", "\u200c": " ", "\u0640": ""})
_DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_DIACRITICS = re.compile(r"[\u064b-\u065f\u0670]")
_TOKEN = re.compile(r"\w+")
 
def tokenize(text: str) -> list[str]:
    text = text.translate(_CHAR_MAP).translate(_DIGIT_MAP).lower()
    text = _DIACRITICS.sub("", text)
    return _TOKEN.findall(text)
 
def token_id(token: str) -> int:
    return zlib.crc32(token.encode("utf-8"))
 
def document_text(payload: dict) -> str:
    """Fields that take part in the lexical index."""
    parts = [payload.get("role_normalized") or "", payload.get("text") or ""]
    for key in ("skills_required", "skills_preferred", "tools", "ai_skills", "soft_skills"):
        value = payload.get(key) or []
        parts.append(" ".join(value) if isinstance(value, list) else str(value))
    return "\n".join(parts)
  
def avg_doc_len(texts: list[str]) -> float:
    lengths = [len(tokenize(t)) for t in texts]
    return sum(lengths) / len(lengths) if lengths else 1.0
 
def doc_sparse(text: str, avgdl: float) -> models.SparseVector:
    """BM25 term weights for a document (IDF is applied by Qdrant)."""
    tokens = tokenize(text)
    norm = K1 * (1 - B + B * len(tokens) / avgdl)
    weights: dict[int, float] = {}
    for tok, f in Counter(tokens).items():
        idx = token_id(tok)
        weights[idx] = weights.get(idx, 0.0) + f * (K1 + 1) / (f + norm)
    return models.SparseVector(indices=list(weights), values=list(weights.values()))
 
def query_sparse(text: str) -> models.SparseVector:
    indices = sorted({token_id(t) for t in tokenize(text)})
    return models.SparseVector(indices=indices, values=[1.0] * len(indices))
 
class LexicalRetriever(Retriever):
    def __init__(
        self,
        client: QdrantClient,
        collection: str = "jobs",
        vector_name: str = "sparse",):
        self.client = client
        self.collection = collection
        self.vector_name = vector_name
    def search(self, request: SearchRequest) -> SearchResponse:
        start = time.perf_counter()
        sv = query_sparse(request.query)
        if not sv.indices:
            return SearchResponse(hits=[], mode="lexical", took_ms=0.0)
        result = self.client.query_points(
            collection_name=self.collection,
            query=sv,
            using=self.vector_name,
            query_filter=build_filter(request.filters),
            limit=request.top_k,
            with_payload=True,)
        hits = [
            Hit(
                ad_id=str((p.payload or {}).get("document_id") or p.id),
                score=p.score,
                payload=p.payload or {},)
            for p in result.points]
        return SearchResponse(
            hits=hits,
            mode="lexical",
            took_ms=(time.perf_counter() - start) * 1000,)