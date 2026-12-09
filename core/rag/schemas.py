from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RAGStatus(str, Enum):
    SUCCESS = "success"
    INSUFFICIENT_INFO = "insufficient_info"
    ERROR = "error"


class ErrorCode(str, Enum):
    RETRIEVAL_FAILED = "retrieval_failed"
    LLM_TIMEOUT = "llm_timeout"
    LLM_UNAVAILABLE = "llm_unavailable"
    LLM_BAD_RESPONSE = "llm_bad_response"
    CONTEXT_TOO_LARGE = "context_too_large"
    INTERNAL = "internal"


class RAGRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    top_k: int = Field(default=5, ge=1, le=10)

    @field_validator("query")
    @classmethod
    def check_query(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("query must not be empty")
        return v


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    role_title: str | None = None
    url: str | None = None
    score: float | None = None


class TokenUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_tokens: int = 0
    output_tokens: int = 0


class RAGError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: ErrorCode
    message: str


class RAGResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: RAGStatus
    answer: str = ""
    sources: list[Source] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    error: RAGError | None = None