"""
Module: run_samples.py
Description: Runs sample questions with the mock retriever and writes reports/sample_run.md (tokens, cost, citation check).
"""
import os
import re
import time
from pathlib import Path

from core.rag.pipeline import answer_question
from core.rag.retriever_client import MockRetriever
from core.rag.schemas import RAGRequest, RAGStatus

QUESTIONS = [
    "python backend developer",
    "Which job needs PyTorch?",
    "Is there a remote machine learning job?",
    "speech recognition engineer degree requirement",
    "data analyst SQL skills",
    "part time data analyst",
    "What is the salary of the Python backend developer?",
    "chef cooking pizza",
]

REPORT_PATH = Path(__file__).resolve().parent / "reports" / "sample_run.md"


def citations_ok(res, retrieved_ids):
    # sources must come from the retrieved ads, and every [id] written
    # in the answer text must be one of the sources
    if res.status != RAGStatus.SUCCESS:
        return "-"
    source_ids = {s.document_id for s in res.sources}
    text_ids = set(re.findall(r"\[([^\]\s]+)\]", res.answer))
    if source_ids and source_ids <= retrieved_ids and text_ids <= source_ids:
        return "OK"
    return "CHECK"


def main():
    price_in = float(os.getenv("RAG_PRICE_INPUT_PER_M") or 0)
    price_out = float(os.getenv("RAG_PRICE_OUTPUT_PER_M") or 0)
    unit = os.getenv("RAG_PRICE_UNIT") or "toman"
    model = os.getenv("RAG_LLM_MODEL", "unknown")

    retriever = MockRetriever()
    rows = []
    details = []
    total_in = 0
    total_out = 0
    total_real = 0.0

    for q in QUESTIONS:
        retrieved_ids = {a.document_id for a in retriever.search(q, 5)}

        start = time.time()
        res = answer_question(RAGRequest(query=q), retriever=retriever)
        seconds = time.time() - start

        total_in += res.usage.input_tokens
        total_out += res.usage.output_tokens
        total_real += res.usage.cost_usd or 0.0

        ids = ", ".join(s.document_id for s in res.sources) or "-"
        check = citations_ok(res, retrieved_ids)
        rows.append(
            f"| {q} | {res.status.value} | {ids} | "
            f"{res.usage.input_tokens} | {res.usage.output_tokens} | {seconds:.1f} | {check} |"
        )

        if res.error:
            text = f"ERROR {res.error.code.value}: {res.error.message}"
        else:
            text = res.answer
        details.append(f"### {q}\n\n{text}\n")

    cost = total_in / 1_000_000 * price_in + total_out / 1_000_000 * price_out
    if price_in == 0 and price_out == 0:
        cost_line = "Cost: price not set in .env, so it was not calculated."
    else:
        cost_line = f"Approx. cost of this run: {cost:.4f} {unit}"
    if total_real > 0:
        cost_line += f" | cost reported by AvalAI: {total_real:.6f} USD"

    lines = [
        "# Sample run report",
        "",
        f"Model: {model}",
        f"Retriever: mock (4 fake ads)",
        "",
        "| Question | Status | Sources | Input tokens | Output tokens | Seconds | Citations |",
        "|---|---|---|---|---|---|---|",
        *rows,
        "",
        f"Total tokens: {total_in} input, {total_out} output",
        cost_line,
        "",
        "## Answers",
        "",
        *details,
    ]
    report = "\n".join(lines)

    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nReport saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()