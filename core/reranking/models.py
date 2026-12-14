"""
Data contracts for the reranking module (core/reranking).

These models define the standard input and output of the reranker.
The Retrieval service produces a list of RetrievedItem objects, and the
RAG pipeline consumes a list of RerankedItem objects.
The ad identifier and the original payload are never modified here.

The identifier of an ad may arrive as "id" (Qdrant), "point_id" (the name
used in the project's sample vector files) or "ad_id" (the output of the
Retrieval service); all three are accepted on input. In the output the value
is always returned, unchanged, in the field "id".
"""

from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


class RetrievedItem(BaseModel):
    """One ad returned by the Retrieval service."""

    model_config = ConfigDict(populate_by_name=True)

    id: str | int = Field(validation_alias=AliasChoices("id", "point_id", "ad_id"))
    score: float = 0.0
    payload: dict[str, Any] = Field(default_factory=dict)

    @field_validator("score", mode="before")
    @classmethod
    def _score_none_is_zero(cls, value):
        # Qdrant may return no score (None); treat it as 0.0.
        return 0.0 if value is None else value

    @field_validator("payload", mode="before")
    @classmethod
    def _payload_none_is_empty(cls, value):
        # Qdrant returns payload=None when payloads are not requested.
        return {} if value is None else value


class RerankRequest(BaseModel):
    """Input of the reranker."""

    query: str = Field(min_length=1)
    results: list[RetrievedItem]
    top_n_input: int | None = None   # how many retrieved items to send to the model
    top_n_output: int | None = None  # how many items to return after reranking


class RerankedItem(BaseModel):
    """One ad after reranking. id and payload are copied unchanged."""

    id: str | int
    rank: int
    rerank_score: float
    retrieval_score: float
    payload: dict[str, Any] = Field(default_factory=dict)


class RerankResponse(BaseModel):
    """Output of the reranker."""

    query: str
    results: list[RerankedItem]
    model: str = ""
    latency_ms: float = 0.0
    fallback_used: bool = False  # True if the original Retrieval order was kept
    # Why the original order was kept: "disabled", "api_error:<kind>",
    # "empty_results", "unexpected_error" or "invalid_input". Empty otherwise.
    fallback_reason: str = ""
