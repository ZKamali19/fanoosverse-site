"""Load the embedding service output (vectors.jsonl) into Qdrant, adding the
sparse vector that lexical search needs and the payload indexes.
Collection layout: `structured` + `text` (dense, cosine) and `sparse` (BM25).
Run from core/:
    python -m retrieval.load_vectors out/vectors.jsonl          
                  # ./qdrant_local
    python -m retrieval.load_vectors out/vectors.jsonl --url http://localhost:6333
An existing collection is kept; pass --recreate to delete and rebuild it."""

import argparse
import json

from qdrant_client import QdrantClient, models

from .lexical import doc_sparse, document_text, tokenize
from .service import create_payload_indexes

VECTOR_NAMES = ("structured", "text")  # as written by core/embedding
BATCH_SIZE = 64  # points per upsert; limits RAM and request size


def scan(path: str) -> tuple[list[int], int, float]:
    """First pass: validate every line without keeping the records in memory.

    Returns the byte offset of the line to load for each point_id (the last one
    wins), the vector size and the average document length for BM25.
    """
    seen: dict[str, tuple[int, int]] = {}  # point_id -> (offset, token count)
    size = None
    offset = 0
    with open(path, "rb") as f:
        for n, line in enumerate(f, start=1):
            if line.strip():
                try:
                    record = json.loads(line)
                    point_id, payload = record["point_id"], record["payload"]
                    sizes = {len(record["vectors"][name]) for name in VECTOR_NAMES}
                    size = size or max(sizes)
                    if sizes != {size} or not size:
                        raise ValueError(f"vector sizes {sizes}, expected {size}")
                    length = len(tokenize(document_text(payload)))
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    raise SystemExit(f"{path}, line {n}: invalid record ({exc!r})")
                seen[point_id] = (offset, length)
            offset += len(line)
    if not seen:
        raise SystemExit("no records in " + path)
    avgdl = sum(length for _, length in seen.values()) / len(seen)
    return sorted(off for off, _ in seen.values()), size, avgdl or 1.0


def read_batches(path: str, offsets: list[int], batch_size: int):
    """Second pass: yield the chosen records, one batch at a time."""
    with open(path, "rb") as f:
        for i in range(0, len(offsets), batch_size):
            batch = []
            for offset in offsets[i:i + batch_size]:
                f.seek(offset)
                batch.append(json.loads(f.readline()))
            yield batch


def to_point(record: dict, avgdl: float) -> models.PointStruct:
    sparse = doc_sparse(document_text(record["payload"]), avgdl)
    return models.PointStruct(
        id=record["point_id"],
        vector={**{name: record["vectors"][name] for name in VECTOR_NAMES}, "sparse": sparse},
        payload=record["payload"])


def load(client: QdrantClient, path: str, collection: str = "jobs",
         recreate: bool = False, batch_size: int = BATCH_SIZE) -> int:
    if batch_size < 1:
        raise SystemExit("batch size must be at least 1")
    exists = client.collection_exists(collection)
    if exists and not recreate:
        raise SystemExit(
            f"collection '{collection}' already exists; use --recreate to delete and rebuild it")
    offsets, size, avgdl = scan(path)  # fails here, before anything is deleted
    if exists:
        client.delete_collection(collection)
    client.create_collection(
        collection,
        vectors_config={
            name: models.VectorParams(size=size, distance=models.Distance.COSINE, on_disk=True)
            for name in VECTOR_NAMES},
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)})
    for batch in read_batches(path, offsets, batch_size):
        client.upsert(collection, points=[to_point(r, avgdl) for r in batch])
    create_payload_indexes(client, collection)
    return len(offsets)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("--url")
    parser.add_argument("--db", default="./qdrant_local")
    parser.add_argument("--collection", default="jobs")
    parser.add_argument("--recreate", action="store_true",
                        help="delete the existing collection first")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    client = QdrantClient(url=args.url) if args.url else QdrantClient(path=args.db)
    print("loaded:", load(client, args.file, args.collection, args.recreate,
                           args.batch_size))
 
if __name__ == "__main__":
    main()