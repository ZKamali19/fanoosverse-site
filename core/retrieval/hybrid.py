import time
from .contract import Hit, SearchRequest, SearchResponse
from .interface import Retriever
 
RRF_K = 60
WEIGHT_SEMANTIC = 0.6
CANDIDATES = 50
 
def rrf_fuse(hit_lists: list[list[Hit]], k: int = RRF_K) -> list[Hit]:

    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank) over the lists."""
    
    scores: dict[str, float] = {}
    first_seen: dict[str, Hit] = {}
    for hits in hit_lists:
        for rank, h in enumerate(hits, start=1):
            scores[h.ad_id] = scores.get(h.ad_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(h.ad_id, h)
    ranked = sorted(scores, key=scores.get, reverse=True)
    return [
        Hit(ad_id=i, score=scores[i], payload=first_seen[i].payload) for i in ranked]
 
def _minmax(hits: list[Hit]) -> dict[str, float]:
    if not hits:
        return {}
    lo = min(h.score for h in hits)
    hi = max(h.score for h in hits)
    if hi == lo:
        return {h.ad_id: 1.0 for h in hits}
    return {h.ad_id: (h.score - lo) / (hi - lo) for h in hits}
 
def weighted_fuse(
    semantic: list[Hit], lexical: list[Hit], w_semantic: float = WEIGHT_SEMANTIC) -> list[Hit]:

    """Weighted sum of min-max normalised scores (missing from a list = 0)."""

    s, l = _minmax(semantic), _minmax(lexical)
    payloads = {h.ad_id: h.payload for h in lexical}
    payloads.update({h.ad_id: h.payload for h in semantic})
    scores = {
        i: w_semantic * s.get(i, 0.0) + (1 - w_semantic) * l.get(i, 0.0)
        for i in payloads}
    ranked = sorted(scores, key=scores.get, reverse=True)
    return [Hit(ad_id=i, score=scores[i], payload=payloads[i]) for i in ranked]
 
class HybridRetriever(Retriever):
    def __init__(
        self,
        semantic: Retriever,
        lexical: Retriever,
        fusion: str = "weighted",
        rrf_k: int = RRF_K,
        w_semantic: float = WEIGHT_SEMANTIC,
        candidates: int = CANDIDATES,):
        if fusion not in ("rrf", "weighted"):
            raise ValueError("fusion must be 'rrf' or 'weighted'")
        self.semantic = semantic
        self.lexical = lexical
        self.fusion = fusion
        self.rrf_k = rrf_k
        self.w_semantic = w_semantic
        self.candidates = candidates
    def search(self, request: SearchRequest) -> SearchResponse:
        start = time.perf_counter()
        pool = request.model_copy(
            update={"top_k": max(self.candidates, request.top_k)})
        sem = self.semantic.search(pool).hits
        lex = self.lexical.search(pool).hits
        if self.fusion == "rrf":
            fused = rrf_fuse([sem, lex], self.rrf_k)
        else:
            fused = weighted_fuse(sem, lex, self.w_semantic)
        return SearchResponse(
            hits=fused[: request.top_k],
            mode="hybrid",
            took_ms=(time.perf_counter() - start) * 1000,)