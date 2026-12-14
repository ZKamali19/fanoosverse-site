"""
Module: test_rerank_pool.py
Description: Tests that a bigger pool is fetched when a reranker is used.
"""
from core.rag import pipeline
from core.rag.llm_client import LLMResult
from core.rag.retriever_client import RetrievedAd
from core.rag.schemas import RAGRequest, RAGStatus


class SpyRetriever:
    def __init__(self, count=20):
        self.top_k_seen = None
        self.ads = [RetrievedAd(document_id=f"a{i}", text=f"text {i}", score=1.0) for i in range(count)]

    def search(self, query, top_k):
        self.top_k_seen = top_k
        return self.ads[:top_k]


def fake_llm(text):
    return lambda system_prompt, user_prompt: LLMResult(text=text, input_tokens=1, output_tokens=1)


def test_reranker_gets_a_bigger_pool_and_top_k_is_kept(monkeypatch):
    text = '{"enough_info": true, "answer": "x [a19]", "cited_ids": ["a19", "a0"]}'
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(text))
    spy = SpyRetriever()

    def reverse(query, ads):
        return list(reversed(ads))

    res = pipeline.answer_question(RAGRequest(query="q", top_k=5), retriever=spy, reranker=reverse)
    assert spy.top_k_seen == 20
    assert res.status == RAGStatus.SUCCESS
    # a19 is first after reversing; a0 ends up outside the top 5, so it was never sent
    assert [s.document_id for s in res.sources] == ["a19"]


def test_without_reranker_the_pool_is_top_k(monkeypatch):
    monkeypatch.delenv("RAG_USE_RERANKER", raising=False)
    text = '{"enough_info": true, "answer": "x [a0]", "cited_ids": ["a0"]}'
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(text))
    spy = SpyRetriever()
    res = pipeline.answer_question(RAGRequest(query="q", top_k=5), retriever=spy)
    assert spy.top_k_seen == 5
    assert res.status == RAGStatus.SUCCESS
