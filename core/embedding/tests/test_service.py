"""Tests for the embedding service: batching, resume, updates, text cut and cost report."""

import json
from types import SimpleNamespace

from core.embedding.client import EmbeddingResult
from core.embedding.service import EmbeddingService, point_id_for

DIM = 3


class FakeClient:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return EmbeddingResult([[0.1234567] * DIM for _ in texts], 10, 10)


def settings(price=None):
    return SimpleNamespace(batch_size=4, model="m", dimension=DIM,
                           price_per_million_tokens=price, price_currency="IRT")


def ad(i, text="body", **extra):
    return {"document_id": f"d{i}", "role_normalized": "Dev", "text": text, **extra}


def write_input(path, ads, extra=()):
    path.write_text("\n".join([json.dumps(a) for a in ads] + list(extra)) + "\n", encoding="utf-8")


def run(tmp_path, client, **kw):
    svc = EmbeddingService(settings(), client=client)
    return svc.run(tmp_path / "in.jsonl", tmp_path / "out" / "v.jsonl", **kw)


def read_out(tmp_path):
    return [json.loads(l) for l in (tmp_path / "out" / "v.jsonl").read_text().splitlines()]


def test_output_layout_and_batching(tmp_path):
    write_input(tmp_path / "in.jsonl", [ad(i) for i in range(5)])
    client = FakeClient()
    stats = run(tmp_path, client)
    assert stats.embedded == 5 and stats.requests == 3  # 2 ads per request
    rec = read_out(tmp_path)[0]
    assert set(rec["vectors"]) == {"structured", "text"}
    assert rec["point_id"] == point_id_for("d0")
    assert rec["vectors"]["text"][0] == 0.123457  # rounded


def test_resume_skips_unchanged_and_reembeds_changed(tmp_path):
    write_input(tmp_path / "in.jsonl", [ad(1), ad(2)])
    run(tmp_path, FakeClient())
    write_input(tmp_path / "in.jsonl", [ad(1), ad(2, text="new body"), ad(3)])
    client = FakeClient()
    stats = run(tmp_path, client)
    assert stats.skipped == 1 and stats.embedded == 2
    ids = [r["point_id"] for r in read_out(tmp_path)]
    assert ids.count(point_id_for("d2")) == 2  # old line stays, last one wins on upsert


def test_invalid_lines_are_counted(tmp_path):
    write_input(tmp_path / "in.jsonl", [ad(1)], extra=["not json", json.dumps({"document_id": "x"})])
    stats = run(tmp_path, FakeClient())
    assert stats.invalid == 2 and stats.embedded == 1


def test_limit(tmp_path):
    write_input(tmp_path / "in.jsonl", [ad(i) for i in range(6)])
    stats = run(tmp_path, FakeClient(), limit=3)
    assert stats.read == 3 and stats.embedded == 3


def test_report_cost(tmp_path):
    svc = EmbeddingService(settings(price=3618.0), client=FakeClient())
    stats = svc.run(*(_prep(tmp_path)))
    rep = svc.report(stats, target_docs=1000)
    assert rep["currency"] == "IRT" and rep["cost"] == round(stats.total_tokens / 1e6 * 3618, 2)
    assert rep["estimate_1000_ads"]["cost"] is not None


def _prep(tmp_path):
    write_input(tmp_path / "in.jsonl", [ad(1), ad(2)])
    return tmp_path / "in.jsonl", tmp_path / "o.jsonl"


def test_long_text_is_cut(tmp_path):
    write_input(tmp_path / "in.jsonl", [ad(1, text="x" * 100)])
    client = FakeClient()
    s = settings()
    s.max_text_chars = 10
    EmbeddingService(s, client=client).run(tmp_path / "in.jsonl", tmp_path / "o.jsonl")
    assert all(len(t) <= 10 for t in client.calls[0])


def test_input_content_hash_is_optional_and_stays_in_payload(tmp_path):
    write_input(tmp_path / "in.jsonl", [ad(1), ad(2, content_hash="upstream-hash")])
    stats = run(tmp_path, FakeClient())
    assert stats.invalid == 0 and stats.embedded == 2
    recs = {r["payload"]["document_id"]: r for r in read_out(tmp_path)}
    assert "content_hash" not in recs["d1"]["payload"]
    assert recs["d2"]["payload"]["content_hash"] == "upstream-hash"
    assert len(recs["d1"]["embedding_hash"]) == 64


def test_structured_change_is_reembedded_even_if_input_hash_is_same(tmp_path):
    write_input(tmp_path / "in.jsonl", [ad(1, content_hash="same", tools=["SQL"])])
    run(tmp_path, FakeClient())
    write_input(tmp_path / "in.jsonl", [ad(1, content_hash="same", tools=["SQL", "dbt"])])
    stats = run(tmp_path, FakeClient())
    assert stats.embedded == 1 and stats.skipped == 0


def test_changed_input_hash_alone_does_not_cost_a_request(tmp_path):
    write_input(tmp_path / "in.jsonl", [ad(1, content_hash="a")])
    run(tmp_path, FakeClient())
    write_input(tmp_path / "in.jsonl", [ad(1, content_hash="b")])
    client = FakeClient()
    stats = run(tmp_path, client)
    assert stats.skipped == 1 and client.calls == []
