"""
Module: retriever_client.py
Description: Retriever interface, a mock retriever for tests, and get_retriever() that picks the real one.
"""
import os
import re
from typing import Protocol

from pydantic import BaseModel, ConfigDict


class RetrievalError(Exception):
    pass


class RetrievedAd(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    role_title: str | None = None
    text: str
    url: str | None = None
    score: float = 0.0
    organization: str | None = None
    location: str | None = None


class Retriever(Protocol):
    def search(self, query: str, top_k: int) -> list[RetrievedAd]: ...


# fake ads for testing without any server
_MOCK_ADS = [
    RetrievedAd(
        document_id="mock_001",
        role_title="Python Backend Developer",
        organization="Example Tech",
        location="Tehran",
        url="https://example.com/jobs/mock_001",
        text="We are hiring a Python backend developer with FastAPI, PostgreSQL and "
             "Docker experience. Minimum 2 years of experience. Onsite in Tehran.",
    ),
    RetrievedAd(
        document_id="mock_002",
        role_title="Machine Learning Engineer",
        organization="Data Co",
        location="Remote",
        url="https://example.com/jobs/mock_002",
        text="Machine learning engineer needed to build NLP models with PyTorch. "
             "Experience with LLM and RAG systems is a plus. Fully remote.",
    ),
    RetrievedAd(
        document_id="mock_003",
        role_title="Speech AI Engineer",
        organization="Voice Lab",
        location="Isfahan",
        url=None,
        text="Speech recognition engineer to work on ASR and text to speech models. "
             "Python and deep learning required. Master degree preferred.",
    ),
    RetrievedAd(
        document_id="mock_004",
        role_title="Data Analyst",
        organization="Retail Group",
        location="Mashhad",
        url="https://example.com/jobs/mock_004",
        text="Data analyst with SQL and Power BI skills to build dashboards. "
             "Part time possible. One year experience.",
    ),
]


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


class MockRetriever:
    # score = share of query words found in the ad
    def search(self, query: str, top_k: int) -> list[RetrievedAd]:
        q = _words(query)
        if not q:
            return []
        found = []
        for ad in _MOCK_ADS:
            common = q & _words((ad.role_title or "") + " " + ad.text)
            if common:
                found.append(ad.model_copy(update={"score": len(common) / len(q)}))
        found.sort(key=lambda a: a.score, reverse=True)
        return found[:top_k]


_real_retriever = None


def get_retriever() -> Retriever:
    global _real_retriever
    mode = os.getenv("RAG_RETRIEVER", "mock").lower()
    if mode == "mock":
        return MockRetriever()
    if mode == "retrieval":
        # one shared adapter, so the search service is created only once
        if _real_retriever is None:
            from core.rag.retrieval_adapter import RetrievalAdapter

            _real_retriever = RetrievalAdapter()
        return _real_retriever
    raise ValueError(f"unknown RAG_RETRIEVER value: {mode}")
