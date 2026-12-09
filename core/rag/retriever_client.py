"""
core/rag/retriever_client.py

Gets job ads for a user query. Two interchangeable implementations:
  - MockRetriever   : fake ads, no network. Used for independent testing.
  - QdrantRetriever : real vector search. The embedding function is injected,
                      so this file does not depend on sentence-transformers.
Select one with get_retriever() via the RAG_RETRIEVER env var (mock | qdrant).
"""
import os
import re
from typing import Callable, Protocol

from pydantic import BaseModel, ConfigDict


class RetrievalError(Exception):
    """Raised when the retrieval backend fails."""


class RetrievedAd(BaseModel):
    """One job ad coming back from retrieval (internal type, not part of the API contract)."""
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


# ---------------------------------------------------------------- mock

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


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


class MockRetriever:
    """Scores ads by word overlap with the query. Returns only ads with score > 0."""

    def search(self, query: str, top_k: int) -> list[RetrievedAd]:
        q = _tokens(query)
        if not q:
            return []
        scored = []
        for ad in _MOCK_ADS:
            overlap = len(q & _tokens((ad.role_title or "") + " " + ad.text))
            if overlap:
                scored.append(ad.model_copy(update={"score": overlap / len(q)}))
        scored.sort(key=lambda a: a.score, reverse=True)
        return scored[:top_k]


# ---------------------------------------------------------------- qdrant

QUERY_PREFIX = "task: search result | query: "  # mandatory for EmbeddingGemma


class QdrantRetriever:
    def __init__(
        self,
        url: str,
        collection: str,
        embed: Callable[[str], list[float]],
        api_key: str | None = None,
        timeout: float = 10.0,
    ) -> None:
        from qdrant_client import QdrantClient  # imported here: mock mode needs no Qdrant

        self._client = QdrantClient(url=url, api_key=api_key, timeout=int(timeout))
        self._collection = collection
        self._embed = embed

    def search(self, query: str, top_k: int) -> list[RetrievedAd]:
        try:
            vector = self._embed(QUERY_PREFIX + query)
            res = self._client.query_points(
                collection_name=self._collection,
                query=vector,
                limit=top_k,
                with_payload=True,
            )
        except Exception as e:
            raise RetrievalError(f"{type(e).__name__}: {e}") from e

        ads = []
        for hit in res.points:
            p = hit.payload or {}
            ads.append(
                RetrievedAd(
                    document_id=str(p.get("document_id") or hit.id),
                    role_title=p.get("role_title") or p.get("role_normalized"),
                    text=p.get("text") or "",
                    url=p.get("url"),  # the sample record has no link field; stays None for now
                    score=float(hit.score),
                    organization=p.get("organization"),
                    location=p.get("location"),
                )
            )
        return ads


# ---------------------------------------------------------------- factory

def get_retriever() -> Retriever:
    mode = os.getenv("RAG_RETRIEVER", "mock").lower()
    if mode == "mock":
        return MockRetriever()
    if mode == "qdrant":
        raise NotImplementedError(
            "Wire QdrantRetriever here once the collection URL and embedding model are confirmed."
        )
    raise ValueError(f"Unknown RAG_RETRIEVER value: {mode!r}")