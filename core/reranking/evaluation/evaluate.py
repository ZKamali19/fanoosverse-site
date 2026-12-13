"""
Quality evaluation of the reranker: ranking before vs after reranking.

For every query in sample_queries.json the script builds a candidate list,
ranks it as "before", runs the reranker to get the "after" ranking, and
compares both with nDCG@k, MRR and Precision@k. It also reports resource
usage (API calls, documents and characters sent, latency).

Two ways to provide candidates:
    --runs FILE   JSON list of {"query", "results": [{"id", "score", "payload"}]}
                  produced by the real Retrieval service (the preferred way).
    --ads FILE    A .jsonl file of ads ({"point_id", "payload"}); the "before"
                  order then comes from a crude keyword score. This is only a
                  stand-in for Retrieval, so use it for a first look only.

Other options:
    --offline     Use a toy local scorer instead of the real API. It only
                  proves that the script works; its numbers mean nothing.

Run from the repository root:
    python -m core.reranking.evaluation.evaluate --ads PATH.jsonl --offline
"""

import argparse
import dataclasses
import json
import math
import re
from pathlib import Path

from core.reranking.client import RerankClient
from core.reranking.config import RerankerConfig
from core.reranking.models import RerankRequest, RetrievedItem
from core.reranking.reranker import Reranker, build_document_text

HERE = Path(__file__).resolve().parent


def tokens(text):
    return set(re.findall(r"\w+", str(text).lower()))


def value_text(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(part) for part in value)
    return str(value)


def is_relevant(item, spec):
    """Relevance label of one ad for one query spec."""
    if spec.get("relevant_ids") is not None:
        return str(item.id) in {str(i) for i in spec["relevant_ids"]}
    criteria = spec.get("criteria") or {}
    if not criteria:
        return False
    for field_name, wanted in criteria.items():
        text = value_text(item.payload.get(field_name)).lower()
        if not any(word.lower() in text for word in wanted):
            return False
    return True


def dcg(relevances):
    return sum(rel / math.log2(position + 2)
               for position, rel in enumerate(relevances))


def ndcg_at(relevances, k, total_relevant):
    ideal = dcg([1] * min(total_relevant, k))
    return dcg(relevances[:k]) / ideal if ideal else 0.0


def reciprocal_rank(relevances):
    for position, rel in enumerate(relevances):
        if rel:
            return 1.0 / (position + 1)
    return 0.0


def precision_at(relevances, k):
    return sum(relevances[:k]) / k


class OfflineClient:
    """Toy scorer (word overlap). Only for testing the script itself."""

    def __init__(self):
        self.calls = 0

    def rerank(self, query, documents, top_n=None):
        self.calls += 1
        query_words = tokens(query)
        scored = [(index, float(len(query_words & tokens(doc))))
                  for index, doc in enumerate(documents)]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored


def candidates_from_ads(path, query):
    """Rank all ads by keyword overlap with the query (Retrieval stand-in)."""
    query_words = tokens(query)
    items = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            payload = record.get("payload", {})
            text = " ".join(value_text(v) for v in payload.values())
            score = float(len(query_words & tokens(text)))
            items.append(RetrievedItem(id=record.get("point_id", record.get("id")),
                                       score=score, payload=payload))
    items.sort(key=lambda item: item.score, reverse=True)
    return items


def candidates_from_runs(runs, query):
    for run in runs:
        if run.get("query") == query:
            return [RetrievedItem(**item) for item in run["results"]]
    return []


def evaluate(args):
    spec_file = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    runs = None
    if args.runs:
        runs = json.loads(Path(args.runs).read_text(encoding="utf-8"))

    # The evaluation always runs the reranker, whatever RERANKER_ENABLED says.
    config = dataclasses.replace(RerankerConfig.from_env(), enabled=True)
    client = OfflineClient() if args.offline else RerankClient(config)
    reranker = Reranker(config, client, fallback_on_error=False)
    k = args.top_out

    rows = []
    usage = {"api_calls": 0, "documents_sent": 0, "chars_sent": 0,
             "latency_ms": 0.0}
    skipped = 0

    for spec in spec_file["queries"]:
        query = spec["query"]
        pool = (candidates_from_runs(runs, query) if runs
                else candidates_from_ads(args.ads, query))
        pool = pool[:args.top_in]
        total_relevant = sum(1 for item in pool if is_relevant(item, spec))
        if not pool or total_relevant == 0:
            skipped += 1
            continue

        before = [1 if is_relevant(item, spec) else 0 for item in pool]
        request = RerankRequest(query=query, results=pool,
                                top_n_input=args.top_in, top_n_output=k)
        response = reranker.rerank(request)
        by_id = {str(item.id): item for item in pool}
        after = [1 if is_relevant(by_id[str(r.id)], spec) else 0
                 for r in response.results]

        usage["api_calls"] += 1
        usage["documents_sent"] += len(pool)
        usage["chars_sent"] += sum(
            len(build_document_text(item, config.text_fields)) for item in pool)
        usage["latency_ms"] += response.latency_ms

        rows.append({
            "query": query,
            "relevant_in_pool": total_relevant,
            "before": {"ndcg": ndcg_at(before, k, total_relevant),
                       "mrr": reciprocal_rank(before[:k]),
                       "precision": precision_at(before, k)},
            "after": {"ndcg": ndcg_at(after, k, total_relevant),
                      "mrr": reciprocal_rank(after),
                      "precision": precision_at(after, k)},
        })

    provider = getattr(client, "usage", None)
    return rows, usage, skipped, provider


def mean(values):
    return sum(values) / len(values) if values else 0.0


def print_report(rows, usage, skipped, args, provider=None):
    k = args.top_out
    print(f"\nEvaluation at k={k}  (queries scored: {len(rows)}, "
          f"skipped without relevant ads: {skipped})")
    if args.offline:
        print("NOTE: offline toy scorer, numbers are NOT a quality result.")
    if not args.runs:
        print("NOTE: 'before' order is a keyword stand-in, not the real Retrieval.")
    print("-" * 64)
    print(f"{'metric':<14}{'before':>10}{'after':>10}{'change':>10}")
    for key, label in (("ndcg", f"nDCG@{k}"), ("mrr", "MRR"),
                       ("precision", f"P@{k}")):
        before = mean([row["before"][key] for row in rows])
        after = mean([row["after"][key] for row in rows])
        print(f"{label:<14}{before:>10.3f}{after:>10.3f}{after - before:>+10.3f}")
    print("-" * 64)
    calls = usage["api_calls"]
    print(f"API calls: {calls}   documents sent: {usage['documents_sent']}   "
          f"characters sent: {usage['chars_sent']}")
    if calls:
        print(f"average latency per query: {usage['latency_ms'] / calls:.0f} ms")
    if provider and provider.get("tokens"):
        print(f"provider-reported tokens: {provider['tokens']}   "
              f"cost: {provider['cost_usd']:.6f} USD "
              f"({provider['cost_irt']:.2f} toman)")
        print(f"average per query: {provider['tokens'] / calls:.0f} tokens, "
              f"{provider['cost_usd'] / calls:.6f} USD")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--queries", default=str(HERE / "sample_queries.json"))
    parser.add_argument("--runs", help="JSON file with Retrieval outputs")
    parser.add_argument("--ads", help="JSONL file of ads (Retrieval stand-in)")
    parser.add_argument("--top-in", type=int, default=50)
    parser.add_argument("--top-out", type=int, default=5)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out", default=str(HERE / "last_report.json"))
    args = parser.parse_args()

    if not args.runs and not args.ads:
        parser.error("provide --runs or --ads")

    rows, usage, skipped, provider = evaluate(args)
    print_report(rows, usage, skipped, args, provider)
    report = {"top_out": args.top_out, "per_query": rows, "usage": usage,
              "provider_usage": provider, "skipped": skipped,
              "offline": args.offline}
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(f"report written to {args.out}")


if __name__ == "__main__":
    main()
