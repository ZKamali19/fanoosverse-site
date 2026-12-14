"""
Module: reranker_adapter.py
Description: Adapter between the RAG pipeline and core/reranking.
"""
from core.rag.retriever_client import RetrievedAd


def _to_item(ad):
    return {
        "id": ad.document_id,
        "score": ad.score,
        "payload": {
            "role_normalized": ad.role_title or "",
            "organization": ad.organization or "",
            "location": ad.location or "",
            "text": ad.text,
        },
    }


def rerank_ads(query: str, ads: list[RetrievedAd]) -> list[RetrievedAd]:
    # reorders ads with core/reranking; keeps the old order if reranking is off or fails
    if len(ads) < 2:
        return ads

    from core.reranking.reranker import rerank_results

    response = rerank_results(query, [_to_item(a) for a in ads], top_n_output=len(ads))
    if response.get("fallback_used"):
        return ads

    by_id = {a.document_id: a for a in ads}
    ordered = []
    for item in response["results"]:
        ad = by_id.get(str(item["id"]))
        if ad is not None:
            ordered.append(ad.model_copy(update={"score": float(item["rerank_score"])}))

    # an ad the reranker left out stays, after the reranked ones
    seen = {a.document_id for a in ordered}
    ordered += [a for a in ads if a.document_id not in seen]
    return ordered
