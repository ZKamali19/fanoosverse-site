"""
Module: pipeline.py
Description: Main RAG flow: retrieve ads, optional rerank, build context, ask the LLM, check the citations.
"""
import json
import os
import re

from core.rag.context_builder import build_context, clean_text
from core.rag.llm_client import LLMError, call_llm
from core.rag.prompt_loader import build_user_prompt, load_prompt
from core.rag.retriever_client import RetrievalError, get_retriever
from core.rag.schemas import (
    ErrorCode,
    RAGError,
    RAGRequest,
    RAGResponse,
    RAGStatus,
    Source,
    TokenUsage,
)

NO_ADS_MESSAGE = "اطلاعات کافی در آگهی‌های موجود پیدا نشد."

SNIPPET_CHARS = 240

# with a reranker we fetch more ads first, then keep only top_k after reranking
RERANK_POOL = 4
RERANK_POOL_MAX = 40

# how an LLMError kind maps to the error code the chat backend sees
LLM_ERROR_CODES = {
    "timeout": ErrorCode.LLM_TIMEOUT,
    "unavailable": ErrorCode.LLM_UNAVAILABLE,
    "auth": ErrorCode.LLM_UNAVAILABLE,
    "bad_response": ErrorCode.LLM_BAD_RESPONSE,
}


def make_snippet(text):
    return clean_text(text)[:SNIPPET_CHARS] or None


def make_error(code, message, usage=None):
    return RAGResponse(
        status=RAGStatus.ERROR,
        usage=usage or TokenUsage(),
        error=RAGError(code=code, message=message),
    )


def pick_reranker(reranker):
    if reranker is None and os.getenv("RAG_USE_RERANKER", "false").lower() == "true":
        from core.rag.reranker_adapter import rerank_ads

        return rerank_ads
    return reranker


def parse_model_answer(text):
    # returns (enough_info, answer, cited_ids) or raises ValueError
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise ValueError("answer is not valid JSON")

    if not isinstance(data, dict):
        raise ValueError("answer is not a JSON object")

    enough = data.get("enough_info")
    answer = data.get("answer")
    cited = data.get("cited_ids", [])

    if not isinstance(enough, bool) or not isinstance(answer, str):
        raise ValueError("missing or wrong type for enough_info / answer")
    if not isinstance(cited, list):
        raise ValueError("cited_ids is not a list")

    return enough, answer.strip(), [str(c) for c in cited]


CITATION_PATTERN = re.compile(r"\[([^\[\]]+)\]")


def find_cited_ids(answer):
    # every id written in square brackets inside the answer text, e.g. [job_1] or [job_1, job_2]
    found = []
    for group in CITATION_PATTERN.findall(answer):
        for part in re.split(r"[,;،\s]+", group):
            if part and part not in found:
                found.append(part)
    return found


def run(request, retriever=None, reranker=None):
    retriever = retriever or get_retriever()
    reranker = pick_reranker(reranker)

    fetch_k = request.top_k
    if reranker:
        fetch_k = min(request.top_k * RERANK_POOL, RERANK_POOL_MAX)

    # 1. retrieval
    try:
        ads = retriever.search(request.query, fetch_k)
    except RetrievalError as e:
        return make_error(ErrorCode.RETRIEVAL_FAILED, str(e))

    # 2. optional reranking (if it fails we just keep the original order)
    if reranker and ads:
        try:
            ads = reranker(request.query, ads)
        except Exception:
            pass
    ads = ads[: request.top_k]

    if not ads:
        return RAGResponse(status=RAGStatus.INSUFFICIENT_INFO, answer=NO_ADS_MESSAGE)

    # 3. context
    context, used_ads = build_context(ads)
    if not used_ads:
        return make_error(ErrorCode.CONTEXT_TOO_LARGE, "no ad fits in the context limit")

    # 4. LLM call
    system_prompt = load_prompt("system.md")
    user_prompt = build_user_prompt(context, request.query)
    try:
        result = call_llm(system_prompt, user_prompt)
    except LLMError as e:
        code = LLM_ERROR_CODES.get(e.kind, ErrorCode.INTERNAL)
        return make_error(code, str(e))

    usage = TokenUsage(
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        cost_usd=result.cost_usd,
    )

    # 5. read the answer
    try:
        enough, answer, cited_ids = parse_model_answer(result.text)
    except ValueError as e:
        return make_error(ErrorCode.LLM_BAD_RESPONSE, str(e), usage)

    # 5b. every [id] written inside the answer text must be an ad that was sent to the model
    allowed_ids = {ad.document_id for ad in used_ads}
    unknown = [i for i in find_cited_ids(answer) if i not in allowed_ids]
    if unknown:
        message = "answer cites ids that were not in the context: " + ", ".join(unknown)
        return make_error(ErrorCode.LLM_BAD_RESPONSE, message, usage)

    if not enough:
        return RAGResponse(status=RAGStatus.INSUFFICIENT_INFO, answer=answer, usage=usage)

    # 6. check the citations against the ads we really sent
    ads_by_id = {ad.document_id: ad for ad in used_ads}
    sources = []
    seen = set()
    for doc_id in cited_ids:
        ad = ads_by_id.get(doc_id)
        if ad is None or doc_id in seen:
            continue  # the model invented this id, or repeated it
        seen.add(doc_id)
        sources.append(
            Source(
                document_id=ad.document_id,
                role_title=ad.role_title,
                url=ad.url,
                score=ad.score,
                organization=ad.organization,
                location=ad.location,
                snippet=make_snippet(ad.text),
            )
        )

    if not sources:
        return make_error(ErrorCode.LLM_BAD_RESPONSE, "answer has no valid citation", usage)

    return RAGResponse(status=RAGStatus.SUCCESS, answer=answer, sources=sources, usage=usage)


def answer_question(request, retriever=None, reranker=None):
    # the chat backend calls this one; it never raises
    try:
        return run(request, retriever, reranker)
    except Exception as e:
        return make_error(ErrorCode.INTERNAL, f"{type(e).__name__}: {e}")
