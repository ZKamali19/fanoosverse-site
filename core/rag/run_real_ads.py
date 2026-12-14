"""
Module: run_real_ads.py
Description: Manual check: runs sample questions over the real ads file with a simple word-overlap search (calls the LLM).
"""
import json
import re
import time
from pathlib import Path

from core.rag.pipeline import answer_question
from core.rag.retriever_client import RetrievedAd
from core.rag.run_samples import citations_ok
from core.rag.schemas import RAGRequest

DATA_FILE = (
    Path(__file__).resolve().parents[2]
    / "sandbox/ai_and_agents/ManiYahyazadeh_Core_Tasks/dataset/main-processed-v3.jsonl"
)

QUESTIONS = [
    "آگهی‌های دورکاری در حوزه هوش مصنوعی کدام‌اند؟",
    "کدام آگهی‌ها پایتون می‌خواهند؟",
    "برای کار با n8n چه مهارت‌هایی لازم است؟",
    "حقوق متخصص Agentic AI چقدر است؟",
    "آگهی آشپز پیتزا",
]


def words(text):
    return set(re.findall(r"\w{2,}", text.lower()))


class JsonlRetriever:
    # test helper only: ranks real ads by word overlap with the query
    def __init__(self, path, limit=300):
        self.ads = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if len(self.ads) >= limit:
                    break
                row = json.loads(line)
                self.ads.append(RetrievedAd(
                    document_id=row["document_id"],
                    role_title=row.get("role_title"),
                    text=row.get("text") or "",
                    organization=row.get("organization"),
                    location=row.get("location"),
                ))

    def search(self, query, top_k):
        q = words(query)
        found = []
        for ad in self.ads:
            common = q & words((ad.role_title or "") + " " + ad.text)
            if common:
                found.append(ad.model_copy(update={"score": len(common) / len(q)}))
        found.sort(key=lambda a: a.score, reverse=True)
        return found[:top_k]


def main():
    retriever = JsonlRetriever(DATA_FILE)
    print(f"loaded {len(retriever.ads)} real ads\n")

    for q in QUESTIONS:
        retrieved = retriever.search(q, 3)
        retrieved_ids = {a.document_id for a in retrieved}

        start = time.time()
        res = answer_question(RAGRequest(query=q, top_k=3), retriever=retriever)
        seconds = time.time() - start

        print("=" * 60)
        print("question:", q)
        print("retrieved:", sorted(retrieved_ids))
        print("status:", res.status.value, "| citations:", citations_ok(res, retrieved_ids))
        print("tokens:", res.usage.input_tokens, "in /", res.usage.output_tokens, "out |", f"{seconds:.1f}s")
        print("answer:", res.answer or res.error)
        print("sources:", [s.document_id for s in res.sources])


if __name__ == "__main__":
    main()