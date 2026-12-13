# core/embedding

Standalone service that turns job ads (JSONL) into vectors ready for Qdrant.
It calls an external embedding API only (no local model). Python 3.10+.

## What it does

Each ad gets two vectors:

| Vector name  | Built from |
|--------------|------------|
| `structured` | `role_normalized`, `seniority`, `domain`, `skills_required`, `skills_preferred`, `tools`, `ai_skills` (one `Label: value` line each; empty fields skipped) |
| `text`       | `text` (the ad body, unchanged) |

All other `JobAd` fields (salary, location, work_mode, ...) are not embedded.
They stay in the payload and are used for Qdrant filters.

### Why these fields

The input structure was checked on `main-processed-v3.jsonl` (203 ads, same
schema as `vdb_payloads.jsonl`).

- `structured` holds what the job *is* (role, seniority, domain, skills, tools).
  It matches short queries such as "senior data engineer, SQL".
- `text` holds the full ad body, for longer natural-language queries.
- Salary, location, work_mode, employment_type, seniority and similar fields are
  exact values. Payload filters in Qdrant are more
  accurate for them than similarity search.
- Ad length in the sample: median 1,822 characters, maximum 5,875.

Output line (JSONL):

```json
{"point_id": "<uuid5 of document_id>", "embedding_hash": "<sha256 of the two texts>",
 "vectors": {"structured": [4096 floats], "text": [4096 floats]},
 "payload": {<the full ad>}}
```

## Model and dimensions

- API: `https://apiex.cloud/api/v1/embeddings`, model `qwen3-embedding-8b`
- Dimension: **4096** (measured with a real call; checked on every response)
- Qdrant collection must match (named vectors, cosine):

```python
from qdrant_client import QdrantClient, models

client = QdrantClient(url="http://localhost:6333")
client.create_collection(
    "jobs",
    vectors_config={
        "structured": models.VectorParams(size=4096, distance=models.Distance.COSINE, on_disk=True),
        "text": models.VectorParams(size=4096, distance=models.Distance.COSINE, on_disk=True),
    },
)
```

The older `ingest_qdrant.py` creates one 768-dim vector and is left unchanged;
it does not match this layout. Point ids and payloads are in the output line
above, so the vectors can be upserted as they are (`id=point_id`,
`vector=vectors`, `payload=payload`).

## Setup and run

```
pip install -r core/embedding/requirements.txt
cp .env.example .env   # then set EMBEDDING_API_KEY (.env is git-ignored)
python -m core.embedding.service --input ads.jsonl --output out/vectors.jsonl
```

Options: `--limit N` (read only N ads), `--target-docs N` (size used for the estimate).
A report is printed and saved to `<output>.stats.json`.

## Configuration

`config.yaml` holds all non-secret settings. Any value can be overridden by an
env var `EMBEDDING_<SECTION>_<KEY>`, for example `EMBEDDING_API_MODEL`,
`EMBEDDING_LIMITS_BATCH_SIZE`. The API key is only read from `EMBEDDING_API_KEY`.

`limits.max_text_chars` (default 20000, `0` = off): longer texts are cut before
sending, so one very long ad cannot make the API reject a batch and stop the run.
It never triggered on the sample (longest ad is 5,875 characters).

Changing the model: set `api.model` and `api.dimension`. Vectors from different
models are not comparable, so a new model needs a new collection and a full re-embed.

### Search side (queries)

Qwen3-Embedding works best when a *query* gets an instruction prefix
(`Instruct: <task>\nQuery: <text>`). Documents are embedded without it, as here.
Use the same model and the same dimension for queries.

## Errors, timeouts, rate limits

- Retries on 429, 5xx, timeouts and connection errors: exponential backoff,
  honors `Retry-After`, up to `retry.max_attempts`.
- Other HTTP errors fail fast with `EmbeddingError` (has `status_code`).
- Client-side limit: `limits.max_requests_per_minute`.
- Response count and vector size are validated.
- On a final failure the run stops; progress is saved and the next run resumes.

## Input fields and `content_hash`

Only `document_id` and some embeddable text are required. The input
`content_hash` is **optional**: the service does not read it and it stays in
the payload unchanged. This works for `main-processed-v3.jsonl` (which has it)
and for files without it.

Change detection uses `embedding_hash`, a SHA-256 of exactly the two texts that
are embedded (the structured text and the ad text). It changes only when a
vector would change. This avoids two problems of relying on an upstream hash:
a change in `skills_required`, `tools` etc. is not missed when the upstream hash
covers other fields, and a changed upstream hash alone does not cost an API call.

## New and updated ads

A state file `<output>.state.jsonl` stores `document_id -> embedding_hash`.

- Same hash: skipped (no API cost).
- New `document_id`: embedded and appended.
- Same `document_id`, new hash: embedded again. `point_id` is derived from
  `document_id`, so a Qdrant upsert replaces the old point.
- If the output holds several lines for one `point_id`, the last one wins.

Use a new output file for a new batch of ads, or keep the same one to resume.
State files written by an older version (key `content_hash`) are not read; start
from a new output file.

## Resource use

- Service RAM: small. The input is streamed and only one request batch
  (default 8 ads = 16 texts) is held in memory.
- Vector size: 4096 float32 = 16 KB per vector, 32 KB per ad (2 vectors).
  About **3.3 GB per 100k ads** in Qdrant RAM. On the 4 GB server this does not
  fit in RAM, so use `on_disk=True` for vectors (as above) or int8 scalar
  quantization.
- Time: requests are sequential (about 0.7 to 1 s per ad). Parallel requests
  inside `max_requests_per_minute` could shorten the total time; not needed now.
- Output file: vectors are stored as JSON text, much larger than in Qdrant
  (roughly 9 GB per 100k ads, estimate). Delete or archive it after loading.

## Time and cost report (sample run)

Real API, all 203 ads from `main-processed-v3.jsonl`, one clean run on a fresh
output file (`--output out/final.jsonl`), requests sequential, 2026-12-10:

| Metric | Value |
|--------|-------|
| Ads embedded | 203 (0 invalid, 0 skipped) |
| Requests | 26 (8 ads = 16 texts each) |
| Tokens (prompt = total) | 191,893 |
| Time | 383 s (about 6.4 min) |
| Tokens per ad (both vectors) | 945 |
| Time per ad | 1.89 s |
| Cost | about 694 Toman |

During this run 5 requests hit a connection error and succeeded on the first retry,
so the retry logic was exercised on the real API.

Estimate for 100,000 ads (linear in the sample):

| Scope | Tokens | Time (sequential) | Cost (Toman) |
|-------|--------|-------------------|--------------|
| 203 ads (measured) | 191,893 | 383 s | about 694 |
| 100,000 ads | about 94.5 million | about 52 h | about 342,000 |

Pricing (apiex.cloud price page): 3,618 Toman per 1M input tokens; output tokens
are free (embeddings have no output tokens). It is set in `config.yaml`
(`cost.price_per_million_tokens`, `cost.currency: IRT`), so the report prints
the cost automatically.

Notes on the estimate:
- Tokens and cost depend on the average ad length. An earlier test run gave
  the same 945 tokens per ad on the full sample; a 3-ad test gave about 1,445, so
  small samples vary. Expect roughly 340,000 to 520,000 Toman for 100k ads.
- Time depends mostly on the API and network. Earlier runs measured about 0.7 s
  per ad (about 19.5 h for 100k); this run measured 1.89 s per ad. Plan for 20 to
  55 hours with sequential requests. Running several requests in parallel
  (within `max_requests_per_minute`) is the first thing to do before a full run.

## Tests

```
pip install -r core/embedding/requirements-dev.txt
pytest core/embedding/tests
```

Unit tests use a fake HTTP session and a fake client, so they need no API key
and make no network calls. They cover text building, retry/backoff, fail-fast
errors, response validation, resume/skip/update logic, the cost report, the text cut and the optional `content_hash`.
`tests/test_real_records.py` runs the whole service (with a fake embedding call)
on 6 real ads from `tests/fixtures/real_ads_6.jsonl`.
22 tests pass.

A 3-ad sample of the real output is in `examples/sample_output_3ads.jsonl`.
