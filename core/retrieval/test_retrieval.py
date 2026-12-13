"""Unit + integration tests (in-memory Qdrant, no model).
Run from core/:  python -m pytest retrieval/test_retrieval.py -q"""

from datetime import date 
import pytest
from qdrant_client import QdrantClient, models
from retrieval.contract import Filters, Hit, SearchRequest
from retrieval.hybrid import HybridRetriever, rrf_fuse, weighted_fuse
from retrieval.lexical import LexicalRetriever, doc_sparse, query_sparse, tokenize
from retrieval.semantic import SemanticRetriever
 
def hit(i, score):
    return Hit(ad_id=i, score=score, payload={})
 
def test_tokenize_normalizes_persian():
    assert tokenize("كارشناس ۱۲") == ["کارشناس", "12"]
 
def test_rrf_prefers_item_in_both_lists():
    out = rrf_fuse([[hit("a", 1), hit("b", 0.5)], [hit("b", 3)]])
    assert out[0].ad_id == "b"
 
def test_weighted_respects_weight():
    sem = [hit("a", 0.9), hit("b", 0.1)]
    lex = [hit("b", 5), hit("a", 1)]
    assert weighted_fuse(sem, lex, 0.9)[0].ad_id == "a"
    assert weighted_fuse(sem, lex, 0.1)[0].ad_id == "b"
 
class FakeEmbedder:
    def embed_query(self, text):
        return [1.0, 0.0]
 
BASE = dict(location="تهران", domain="ai", seniority="junior", work_mode=["remote"],
            employment_type="full_time", salary_min=50, experience_years_min=1,
            collected_at="2026-11-01T00:00:00", text="python developer")
OTHER = dict(location="اصفهان", domain="web", seniority="senior", work_mode=["onsite"],
             employment_type="part_time", salary_min=10, experience_years_min=8,
             collected_at="2026-01-01T00:00:00", text="python developer")
 
@pytest.fixture
def client():
    c = QdrantClient(":memory:")
    c.create_collection(
        "jobs",
        vectors_config={"dense": models.VectorParams(size=2, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)})
    c.upsert("jobs", points=[
        models.PointStruct(
            id=n, payload={**p, "document_id": name},
            vector={"dense": [1.0, 0.1 * n], "sparse": doc_sparse(p["text"], 2.0)})
        for n, (name, p) in enumerate([("match", BASE), ("other", OTHER)], start=1)])
    return c
 
@pytest.mark.parametrize("filters", [
    Filters(location=["تهران"]), Filters(domain=["ai"]), Filters(seniority=["junior"]),
    Filters(work_mode=["remote"]), Filters(employment_type=["full_time"]),
    Filters(salary_min=40), Filters(experience_years_max=3),
    Filters(collected_after=date(2026, 6, 1)),])

@pytest.mark.parametrize("fusion", ["rrf", "weighted"])
def test_every_filter(client, filters, fusion):
    hybrid = HybridRetriever(SemanticRetriever(client, FakeEmbedder()),
                             LexicalRetriever(client), fusion=fusion)
    res = hybrid.search(SearchRequest(query="python", filters=filters))
    assert [h.ad_id for h in res.hits] == ["match"]
  
def test_empty_query_has_no_lexical_hits(client):
    assert query_sparse("!!!").indices == []
    assert LexicalRetriever(client).search(SearchRequest(query="!!!")).hits == []
 
def test_expired_ads_hidden_by_default():
    c = QdrantClient(":memory:")
    c.create_collection(
        "jobs",
        vectors_config={"dense": models.VectorParams(size=2, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)})
    c.upsert("jobs", points=[
        models.PointStruct(
            id=n, payload={**BASE, "document_id": name, **extra},
            vector={"dense": [1.0, 0.1 * n], "sparse": doc_sparse(BASE["text"], 2.0)})
        for n, (name, extra) in enumerate(
            [("live", {"is_expired": False}), ("old", {"is_expired": True}), ("none", {})],
            start=1)])
    semantic = SemanticRetriever(c, FakeEmbedder())
    default = {h.ad_id for h in semantic.search(SearchRequest(query="python")).hits}
    assert default == {"live", "none"}
    everything = semantic.search(
        SearchRequest(query="python", filters=Filters(include_expired=True)))
    assert {h.ad_id for h in everything.hits} == {"live", "old", "none"}
 
def test_load_vectors_and_multivector_search(tmp_path):
    import json
 
    from retrieval.load_vectors import load
    from retrieval.service import RetrievalService, vector_names
 
    rows = [("nlp", [1, 0], [0.9, 0.1], "python nlp"), ("web", [0, 1], [0, 1], "react css")]
    path = tmp_path / "vectors.jsonl"
    path.write_text("\n".join(json.dumps({
        "point_id": f"00000000-0000-0000-0000-00000000000{n}", "embedding_hash": "h",
        "vectors": {"structured": vs, "text": vt},
        "payload": {"document_id": name, "role_normalized": name, "text": text}})
        for n, (name, vs, vt, text) in enumerate(rows, start=1)))
    client = QdrantClient(":memory:")
    assert load(client, str(path)) == 2
    assert vector_names(client, "jobs") == {"structured", "text"}
    service = RetrievalService(client, FakeEmbedder())
    for mode in ("semantic", "lexical", "hybrid"):
        hits = service.search(SearchRequest(query="python nlp", mode=mode)).hits
        assert hits[0].ad_id == "nlp"


def write_jsonl(path, records):
    import json
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return str(path)


def record(n, text):
    return {"point_id": f"00000000-0000-0000-0000-{n:012d}",
            "vectors": {"structured": [1, 0], "text": [0, 1]},
            "payload": {"document_id": f"ad{n}", "text": text}}


def test_load_in_batches_last_line_wins(tmp_path):
    from retrieval.load_vectors import load

    records = [record(n, "old") for n in range(1, 6)] + [record(1, "new")]
    client = QdrantClient(":memory:")
    assert load(client, write_jsonl(tmp_path / "v.jsonl", records), batch_size=2) == 5
    assert client.count("jobs").count == 5
    assert client.retrieve("jobs", [records[0]["point_id"]])[0].payload["text"] == "new"


def test_invalid_line_keeps_existing_collection(tmp_path):
    from retrieval.load_vectors import load

    client = QdrantClient(":memory:")
    load(client, write_jsonl(tmp_path / "good.jsonl", [record(1, "a")]))
    bad = record(2, "b")
    del bad["vectors"]["text"]
    path = write_jsonl(tmp_path / "bad.jsonl", [record(3, "c"), bad])
    with pytest.raises(SystemExit, match="line 2"):
        load(client, path, recreate=True)
    assert client.count("jobs").count == 1


def test_existing_collection_needs_recreate(tmp_path):
    from retrieval.load_vectors import load

    client = QdrantClient(":memory:")
    path = write_jsonl(tmp_path / "v.jsonl", [record(1, "a")])
    load(client, path)
    with pytest.raises(SystemExit, match="--recreate"):
        load(client, path)
    assert load(client, path, recreate=True) == 1


def test_core_embedding_sample_output():
    import json
    from pathlib import Path

    from retrieval.load_vectors import load
    from retrieval.service import RetrievalService

    path = Path(__file__).parents[1] / "embedding" / "examples" / "sample_output_3ads.jsonl"
    first = json.loads(path.read_text(encoding="utf-8").splitlines()[0])

    class DocumentEmbedder:
        def embed_query(self, text):
            return first["vectors"]["structured"]

    client = QdrantClient(":memory:")
    assert load(client, str(path)) == 3
    vectors = client.get_collection("jobs").config.params.vectors
    assert {name: v.size for name, v in vectors.items()} == {"structured": 4096, "text": 4096}
    hits = RetrievalService(client, DocumentEmbedder()).search(
        SearchRequest(query="x", mode="semantic", filters=Filters(include_expired=True))).hits
    assert hits[0].ad_id == first["payload"]["document_id"]
