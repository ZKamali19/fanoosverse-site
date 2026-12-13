import time
from .contract import Hit, SearchRequest, SearchResponse
from .interface import Retriever

_FAKE_ADS = [
    ("mock-001", "AI Engineer", "تهران", "onsite"),
    ("mock-002", "Backend Developer", "تهران", "remote"),
    ("mock-003", "Data Scientist", "اصفهان", "hybrid"),]

class MockRetriever(Retriever):
    def search(self, request: SearchRequest) -> SearchResponse:
        start = time.perf_counter()
        hits = [
            Hit(
                ad_id=ad_id,
                score=round(1.0 - i * 0.1, 2),
                payload={"role_normalized": role, "location": loc, "work_mode": [mode]},)
                
            for i, (ad_id, role, loc, mode) in enumerate(_FAKE_ADS)
            ][: request.top_k]
        return SearchResponse(
            hits=hits,
            mode=request.mode,
            took_ms=(time.perf_counter() - start) * 1000,)