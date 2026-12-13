from datetime import date
from typing import Literal
from pydantic import BaseModel, Field
 
class Filters(BaseModel):
    location: list[str] | None = None
    domain: list[str] | None = None
    seniority: list[str] | None = None
    work_mode: list[str] | None = None
    employment_type: list[str] | None = None
    salary_min: int | None = None
    experience_years_max: int | None = None
    collected_after: date | None = None
    include_expired: bool = False
 
class SearchRequest(BaseModel):
    query: str
    mode: Literal["semantic", "lexical", "hybrid"] = "hybrid"
    top_k: int = Field(10, ge=1, le=100)
    filters: Filters | None = None
 
class Hit(BaseModel):
    ad_id: str
    score: float
    payload: dict
 
class SearchResponse(BaseModel):
    hits: list[Hit]
    mode: str
    took_ms: float