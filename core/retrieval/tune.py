"""Try different Hybrid parameters (RRF k, semantic weight) on the eval queries.
Run from the core/ folder, after dev_demo has built the local collection:
    python -m retrieval.tune
Semantic and lexical searches run once per query; every setting only re-mixes them."""
 
import argparse
import json
import statistics
from qdrant_client import QdrantClient
from .contract import SearchRequest
from .evaluate import DEFAULT_QUERIES, K, score_query, to_filters
from .hybrid import CANDIDATES, rrf_fuse, weighted_fuse
from .lexical import LexicalRetriever
from .service import build_semantic, default_embedder
 
RRF_KS = [5, 10, 30, 60, 100]
WEIGHTS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
 
def mean_scores(rows: list[dict]) -> tuple[float, float, float]:
    return (
        statistics.mean(r["recall"] for r in rows),
        statistics.mean(r["precision"] for r in rows),
        statistics.mean(r["mrr"] for r in rows),)
 
def evaluate_lists(per_query: list[dict], fuse) -> list[dict]:
    out = []
    for q in per_query:
        hits = fuse(q["sem"], q["lex"])
        out.append(score_query([h.ad_id for h in hits], q["relevant"], K))
    return out
 
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="./qdrant_local")
    parser.add_argument("--queries", default=str(DEFAULT_QUERIES))
    args = parser.parse_args()
    queries = json.load(open(args.queries, encoding="utf-8"))
    client = QdrantClient(path=args.db)
    embedder = default_embedder(client)
    embedder.embed_query("warmup")
    sem = build_semantic(client, embedder)
    lex = LexicalRetriever(client)
    per_query = []
    for q in queries:
        req = SearchRequest(
            query=q["query"], mode="hybrid", top_k=CANDIDATES,
            filters=to_filters(q["filters"]),)
        per_query.append({
            "sem": sem.search(req).hits,
            "lex": lex.search(req).hits,
            "relevant": set(q["relevant"]),})
 
    rows = [("semantic only", lambda s, l: s), ("lexical only", lambda s, l: l)]
    rows += [(f"RRF k={k}", lambda s, l, k=k: rrf_fuse([s, l], k)) for k in RRF_KS]
    rows += [
        (f"weighted w_sem={w}", lambda s, l, w=w: weighted_fuse(s, l, w))
        for w in WEIGHTS]
 
    print(f"\n{'setting':<22}{f'Recall@{K}':>11}{f'Prec@{K}':>10}{f'MRR@{K}':>9}")
    for name, fuse in rows:
        rec, prec, mrr = mean_scores(evaluate_lists(per_query, fuse))
        print(f"{name:<22}{rec:>11.3f}{prec:>10.3f}{mrr:>9.3f}")
    client.close()
 
if __name__ == "__main__":
    main()