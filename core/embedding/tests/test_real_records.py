"""Run the service on 6 real ads (tests/fixtures/real_ads_6.jsonl) with a fake client.

No network and no API key: only the embedding call is faked. Everything else
(parsing, text building, hashing, batching, output and state files) is real.
"""

import json
from pathlib import Path
from types import SimpleNamespace

from core.embedding.client import EmbeddingResult
from core.embedding.service import VECTOR_NAMES, EmbeddingService, point_id_for

FIXTURE = Path(__file__).parent / "fixtures" / "real_ads_6.jsonl"
DIM = 4


class FakeClient:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return EmbeddingResult([[0.25] * DIM for _ in texts], len(texts), len(texts))


def make_service(client):
    settings = SimpleNamespace(batch_size=16, model="m", dimension=DIM, max_text_chars=20000,
                               price_per_million_tokens=None, price_currency="IRT")
    return EmbeddingService(settings, client=client)


def real_ads():
    return [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line]


def test_real_ads_are_embedded_and_written(tmp_path):
    client = FakeClient()
    out = tmp_path / "v.jsonl"
    stats = make_service(client).run(FIXTURE, out)
    assert stats.read == 6 and stats.embedded == 6 and stats.invalid == 0

    recs = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    ads = real_ads()
    assert [r["payload"] for r in recs] == ads  # payload is the unchanged ad
    assert len({r["point_id"] for r in recs}) == 6
    for rec, ad in zip(recs, ads):
        assert rec["point_id"] == point_id_for(ad["document_id"])
        assert set(rec["vectors"]) == set(VECTOR_NAMES)
        assert all(len(v) == DIM for v in rec["vectors"].values())
        assert len(rec["embedding_hash"]) == 64


def test_real_ads_send_expected_texts(tmp_path):
    client = FakeClient()
    make_service(client).run(FIXTURE, tmp_path / "v.jsonl")
    texts = [t for call in client.calls for t in call]
    ads = real_ads()
    assert len(texts) == 12  # 2 texts per ad
    for i, ad in enumerate(ads):
        assert texts[2 * i].startswith("Role: " + ad["role_normalized"])
        assert texts[2 * i + 1] == ad["text"].strip()


def test_real_ads_second_run_is_free(tmp_path):
    out = tmp_path / "v.jsonl"
    make_service(FakeClient()).run(FIXTURE, out)
    client = FakeClient()
    stats = make_service(client).run(FIXTURE, out)
    assert stats.skipped == 6 and stats.embedded == 0 and client.calls == []


def test_real_ads_work_without_input_content_hash(tmp_path):
    src = tmp_path / "no_hash.jsonl"
    rows = []
    for ad in real_ads():
        ad.pop("content_hash", None)
        rows.append(json.dumps(ad, ensure_ascii=False))
    src.write_text("\n".join(rows) + "\n", encoding="utf-8")
    stats = make_service(FakeClient()).run(src, tmp_path / "v.jsonl")
    assert stats.embedded == 6 and stats.invalid == 0
