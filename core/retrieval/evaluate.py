"""Compare semantic / lexical / hybrid (RRF, weighted) on the evaluation queries.
Run from the core/ folder, after dev_demo has built the local collection:
    python -m retrieval.evaluate"""
 
import argparse
import json
import statistics
from datetime import date
from pathlib import Path 
from qdrant_client import QdrantClient
from .contract import Filters, SearchRequest
from .hybrid import HybridRetriever
from .lexical import LexicalRetriever
from .service import build_semantic, default_embedder
 
K = 10
DEFAULT_QUERIES = Path(__file__).parent / "eval" / "eval_queries.json"
 
def to_filters(raw: dict | None) -> Filters | None:
    if not raw:
        return None
    raw = dict(raw)
    if "collected_after" in raw:
        raw["collected_after"] = date.fromisoformat(raw["collected_after"])
    return Filters(**raw)
 
def score_query(ranked_ids: list[str], relevant: set[str], k: int = K) -> dict:
    top = ranked_ids[:k]
    hits = [i for i in top if i in relevant]
    rr = 0.0
    for rank, i in enumerate(top, start=1):
        if i in relevant:
            rr = 1.0 / rank
            break
    return {
        "recall": len(hits) / len(relevant) if relevant else 0.0,
        "precision": len(hits) / k,
        "mrr": rr,}
 
def run_eval(retrievers: dict, queries: list[dict], k: int = K) -> dict:
    results = {name: [] for name in retrievers}
    for name, retriever in retrievers.items():
        for q in queries:
            req = SearchRequest(
                query=q["query"], mode="hybrid", top_k=k, filters=to_filters(q["filters"]))
            resp = retriever.search(req)
            m = score_query([h.ad_id for h in resp.hits], set(q["relevant"]), k)
            m.update(id=q["id"], lang=q["lang"], filtered=bool(q["filters"]),
                     ms=resp.took_ms)
            results[name].append(m)
    return results
 
def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "recall": 0, "precision": 0, "mrr": 0}
    return {
        "n": len(rows),
        "recall": statistics.mean(r["recall"] for r in rows),
        "precision": statistics.mean(r["precision"] for r in rows),
        "mrr": statistics.mean(r["mrr"] for r in rows),}
 
def print_report(results: dict, k: int = K) -> None:
    groups = {
        "ALL": lambda r: True,
        "English": lambda r: r["lang"] == "en",
        "Persian": lambda r: r["lang"] == "fa",
        "no filter": lambda r: not r["filtered"],
        "with filter": lambda r: r["filtered"],}
    for gname, pred in groups.items():
        print(f"\n=== {gname} ===")
        print(f"{'method':<18}{'n':>3}{f'Recall@{k}':>12}{f'Prec@{k}':>10}{f'MRR@{k}':>9}")
        for name, rows in results.items():
            s = summarize([r for r in rows if pred(r)])
            print(f"{name:<18}{s['n']:>3}{s['recall']:>12.3f}{s['precision']:>10.3f}{s['mrr']:>9.3f}")
    print("\n=== latency (ms, local laptop, model already loaded) ===")
    for name, rows in results.items():
        ms = sorted(r["ms"] for r in rows)
        p95 = ms[min(len(ms) - 1, int(0.95 * len(ms)))]
        print(f"{name:<18} median {statistics.median(ms):7.1f}   p95 {p95:7.1f}")
 
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="./qdrant_local")
    parser.add_argument("--queries", default=str(DEFAULT_QUERIES))
    parser.add_argument("--out", default="./eval_results.json")
    args = parser.parse_args()
    queries = json.load(open(args.queries, encoding="utf-8"))
    client = QdrantClient(path=args.db)
    embedder = default_embedder(client)
    embedder.embed_query("warmup")  # load the model once, outside the timing
    sem = build_semantic(client, embedder)
    lex = LexicalRetriever(client)
    retrievers = {
        "semantic": sem,
        "lexical": lex,
        "hybrid_rrf": HybridRetriever(sem, lex, fusion="rrf"),
        "hybrid_weighted": HybridRetriever(sem, lex, fusion="weighted"),}
    results = run_eval(retrievers, queries)
    print_report(results)
    json.dump(results, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\nper-query results saved to {args.out}")
    client.close()
 
if __name__ == "__main__":
    main()