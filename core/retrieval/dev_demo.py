"""Local demo: ingest a JSONL (dense + sparse vectors) into on-disk Qdrant and
run semantic and lexical searches.
Accepts two file formats (one JSON object per line):
  1. {"point_id", "vector", "payload"}  -> payload is used, the vector is ignored
  2. a flat record such as main-processed-v3.jsonl (fields at top level)
Run from the core/ folder:
    python -m retrieval.dev_demo --file /path/to/main-processed-v3.jsonl
Next runs can skip the slow embedding step:
    python -m retrieval.dev_demo --file ... --skip-ingest"""

import argparse
import json
import uuid 
from qdrant_client import QdrantClient, models
from .contract import Filters, SearchRequest
from .hybrid import HybridRetriever
from .lexical import LexicalRetriever, avg_doc_len, doc_sparse, document_text
from .semantic import GemmaEmbedder, SemanticRetriever
 
COLLECTION = "jobs"
DOC_PREFIX = "title: none | text: "
 
def load_records(path: str) -> list[tuple[str, dict]]:
    """Return (point_id, payload) pairs."""
    out = []
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        payload = r["payload"] if isinstance(r.get("payload"), dict) else r
        key = payload.get("document_id") or payload.get("content_hash") or line
        point_id = r.get("point_id") or str(uuid.uuid5(uuid.NAMESPACE_URL, str(key)))
        out.append((point_id, payload))
    return out
 
def ingest(client: QdrantClient, path: str, embedder: GemmaEmbedder) -> int:
    records = load_records(path)
    embedder.embed_query("warmup")  # loads the model
    model = embedder._model
    texts = [str(p.get("text", "")) for _, p in records]
    print(f"embedding {len(texts)} documents (this can take a few minutes)...")
    if hasattr(model, "encode_document"):
        dense = model.encode_document(texts, normalize_embeddings=True, batch_size=8)
    else:
        dense = model.encode(
            [DOC_PREFIX + t for t in texts], normalize_embeddings=True, batch_size=8)
    lex_texts = [document_text(p) for _, p in records]
    avgdl = avg_doc_len(lex_texts)
    print(f"avgdl = {avgdl:.1f} tokens")
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config={
            "dense": models.VectorParams(size=768, distance=models.Distance.COSINE)},
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},)
    client.upsert(
        COLLECTION,
        points=[
            models.PointStruct(
                id=pid,
                vector={"dense": d.tolist(), "sparse": doc_sparse(lt, avgdl)},
                payload=p,)
            for (pid, p), d, lt in zip(records, dense, lex_texts)],)
    return len(records)
 
def show(title: str, response) -> None:
    print(f"\n=== {title} ({response.took_ms:.0f} ms) ===")
    for h in response.hits:
        p = h.payload
        print(f"  {h.score:.4f} | {h.ad_id[:14]} | {p.get('role_normalized')} | "
              f"{p.get('location')} | {p.get('work_mode')} | {p.get('salary_min')}")
 
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    parser.add_argument("--db", default="./qdrant_local")
    parser.add_argument("--skip-ingest", action="store_true")
    args = parser.parse_args()
    client = QdrantClient(path=args.db)
    embedder = GemmaEmbedder()
    if args.skip_ingest and client.collection_exists(COLLECTION):
        print("using existing collection:", client.count(COLLECTION).count, "records")
    else:
        print("ingested:", ingest(client, args.file, embedder), "records")
    semantic = SemanticRetriever(client, embedder, COLLECTION)
    lexical = LexicalRetriever(client, COLLECTION)
    hybrid_rrf = HybridRetriever(semantic, lexical, fusion="rrf")
    hybrid_w = HybridRetriever(semantic, lexical, fusion="weighted")
    for q in ["python backend developer", "speech recognition engineer",
              "متخصص یادگیری ماشین"]:
        show(f"SEMANTIC: {q}",
             semantic.search(SearchRequest(query=q, mode="semantic", top_k=3)))
        show(f"LEXICAL: {q}",
             lexical.search(SearchRequest(query=q, mode="lexical", top_k=3)))
        show(f"HYBRID RRF: {q}",
             hybrid_rrf.search(SearchRequest(query=q, mode="hybrid", top_k=3)))
        show(f"HYBRID WEIGHTED: {q}",
             hybrid_w.search(SearchRequest(query=q, mode="hybrid", top_k=3)))
    show("HYBRID RRF: ai engineer + work_mode=remote",
         hybrid_rrf.search(SearchRequest(
             query="ai engineer", mode="hybrid", top_k=3,
             filters=Filters(work_mode=["remote"]))))
    show("HYBRID RRF: data analyst + seniority=junior",
         hybrid_rrf.search(SearchRequest(
             query="data analyst", mode="hybrid", top_k=3,
             filters=Filters(seniority=["junior"]))))
    client.close()
 
if __name__ == "__main__":
    main()