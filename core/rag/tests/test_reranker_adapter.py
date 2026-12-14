"""
Module: test_reranker_adapter.py
Description: Tests of the reranker adapter with a fake core/reranking.
"""
import core.reranking.reranker as reranking
from core.rag import reranker_adapter
from core.rag.retriever_client import RetrievedAd


def make(doc_id):
    return RetrievedAd(document_id=doc_id, text="text " + doc_id, score=0.5)


def test_ads_are_reordered(monkeypatch):
    def fake(query, results, top_n_input=None, top_n_output=None):
        return {"fallback_used": False, "results": [
            {"id": "b", "rank": 1, "rerank_score": 0.9},
            {"id": "a", "rank": 2, "rerank_score": 0.1},
        ]}

    monkeypatch.setattr(reranking, "rerank_results", fake)
    out = reranker_adapter.rerank_ads("q", [make("a"), make("b"), make("c")])
    assert [x.document_id for x in out] == ["b", "a", "c"]
    assert out[0].score == 0.9


def test_fallback_keeps_original_order(monkeypatch):
    def fake(query, results, top_n_input=None, top_n_output=None):
        return {"fallback_used": True, "results": []}

    monkeypatch.setattr(reranking, "rerank_results", fake)
    ads = [make("a"), make("b")]
    out = reranker_adapter.rerank_ads("q", ads)
    assert [x.document_id for x in out] == ["a", "b"]