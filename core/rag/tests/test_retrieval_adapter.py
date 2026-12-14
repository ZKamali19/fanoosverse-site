"""
Module: test_retrieval_adapter.py
Description: Tests of the retrieval adapter with a fake search service.
"""
from types import SimpleNamespace

import pytest

from core.rag import retrieval_adapter, retriever_client
from core.rag.retrieval_adapter import RetrievalAdapter, hit_to_ad
from core.rag.retriever_client import RetrievalError


class FakeRequest:
    def __init__(self, query, mode, top_k):
        self.query = query
        self.mode = mode
        self.top_k = top_k


class FakeService:
    def __init__(self, hits=None, fail_modes=()):
        self.hits = hits or []
        self.fail_modes = fail_modes
        self.modes = []
        self.requests = []

    def search(self, request):
        self.modes.append(request.mode)
        self.requests.append(request)
        if request.mode in self.fail_modes:
            raise RuntimeError("embedding api down")
        return SimpleNamespace(hits=self.hits)


def make_hit(ad_id="job_1", score=0.7, **payload):
    return SimpleNamespace(ad_id=ad_id, score=score, payload=payload)


def make_adapter(service):
    return RetrievalAdapter(service=service, request_cls=FakeRequest)


def test_hit_is_converted():
    hit = make_hit(
        role_normalized="ML Engineer",
        text="some ad text",
        organization="Acme",
        location=["Tehran", "Karaj"],
    )
    ad = hit_to_ad(hit)
    assert ad.document_id == "job_1"
    assert ad.role_title == "ML Engineer"
    assert ad.organization == "Acme"
    assert ad.location == "Tehran, Karaj"
    assert ad.url is None
    assert ad.score == 0.7


def test_url_is_used_when_the_payload_has_one():
    ad = hit_to_ad(make_hit(text="t", url="https://example.com/a"))
    assert ad.url == "https://example.com/a"


def test_search_passes_top_k_and_mode(monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "hybrid")
    service = FakeService(hits=[make_hit(text="a"), make_hit("job_2", text="b")])
    ads = make_adapter(service).search("python", 2)
    assert [a.document_id for a in ads] == ["job_1", "job_2"]
    assert service.modes == ["hybrid"]
    assert service.requests[0].top_k == 2


def test_falls_back_to_lexical(monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "hybrid")
    service = FakeService(hits=[make_hit(text="a")], fail_modes=("hybrid",))
    ads = make_adapter(service).search("python", 5)
    assert len(ads) == 1
    assert service.modes == ["hybrid", "lexical"]


def test_error_when_every_mode_fails(monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "hybrid")
    service = FakeService(fail_modes=("hybrid", "lexical"))
    with pytest.raises(RetrievalError):
        make_adapter(service).search("python", 5)


def test_lexical_mode_is_tried_only_once(monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "lexical")
    service = FakeService(fail_modes=("lexical",))
    with pytest.raises(RetrievalError):
        make_adapter(service).search("python", 5)
    assert service.modes == ["lexical"]


def test_missing_retrieval_package(monkeypatch):
    def not_installed():
        raise ImportError("no module named retrieval")

    monkeypatch.setattr(retrieval_adapter, "_load_retrieval", not_installed)
    with pytest.raises(RetrievalError):
        RetrievalAdapter().search("python", 5)


def test_factory_returns_one_shared_adapter(monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVER", "retrieval")
    monkeypatch.setattr(retriever_client, "_real_retriever", None)
    first = retriever_client.get_retriever()
    assert isinstance(first, RetrievalAdapter)
    assert retriever_client.get_retriever() is first


def test_embedding_failure_pauses_semantic_search(monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "hybrid")
    service = FakeService(hits=[make_hit(text="a")], fail_modes=("hybrid",))
    adapter = make_adapter(service)
    adapter.search("python", 5)
    adapter.search("python", 5)
    assert service.modes == ["hybrid", "lexical", "lexical"]

    adapter.embedding_down_until = 0.0  # the pause is over
    adapter.search("python", 5)
    assert service.modes == ["hybrid", "lexical", "lexical", "hybrid", "lexical"]


def test_embedding_failure_pauses_semantic_search(monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "hybrid")
    service = FakeService(hits=[make_hit(text="a")], fail_modes=("hybrid",))
    adapter = make_adapter(service)
    adapter.search("python", 5)
    adapter.search("python", 5)
    assert service.modes == ["hybrid", "lexical", "lexical"]

    adapter.embedding_down_until = 0.0  # the pause is over
    adapter.search("python", 5)
    assert service.modes == ["hybrid", "lexical", "lexical", "hybrid", "lexical"]
