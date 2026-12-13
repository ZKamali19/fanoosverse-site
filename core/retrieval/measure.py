"""RAM / CPU / latency on 2 cores.
Run from core/:  taskset -c 0,1 python -m retrieval.measure"""

import json
import resource
import statistics
import time 
from qdrant_client import QdrantClient
from .contract import SearchRequest
from .evaluate import DEFAULT_QUERIES, to_filters
from .hybrid import HybridRetriever
from .lexical import LexicalRetriever
from .service import build_semantic, default_embedder
 
ROUNDS = 3
 
def peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KB
 
def main() -> None:
    queries = json.load(open(DEFAULT_QUERIES, encoding="utf-8"))
    client = QdrantClient(path="./qdrant_local")
    print(f"RAM after imports + Qdrant: {peak_mb():.0f} MB")
    embedder = default_embedder(client)  # embedding API, no local model
    start = time.perf_counter()
    embedder.embed_query("warmup")
    print(f"first API call: {time.perf_counter() - start:.1f} s, RAM: {peak_mb():.0f} MB")
    sem = build_semantic(client, embedder)
    lex = LexicalRetriever(client)
    retrievers = {"semantic": sem, "lexical": lex,
                  "hybrid": HybridRetriever(sem, lex, fusion="weighted")}
    for name, retriever in retrievers.items():
        ms = []
        wall, cpu = time.perf_counter(), time.process_time()
        for _ in range(ROUNDS):
            for q in queries:
                req = SearchRequest(query=q["query"], filters=to_filters(q["filters"]))
                ms.append(retriever.search(req).took_ms)
        used = (time.process_time() - cpu) / (time.perf_counter() - wall) * 100
        ms.sort()
        print(f"{name:<9} median {statistics.median(ms):7.1f} ms   "
              f"p95 {ms[int(0.95 * (len(ms) - 1))]:7.1f} ms   CPU {used:4.0f}% (max 200%)")
    print(f"peak RAM: {peak_mb():.0f} MB (limit 4096)")
    client.close()
 
if __name__ == "__main__":
    main()