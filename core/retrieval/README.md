# core/retrieval

Job-ad search for Core: semantic, lexical (BM25) and hybrid search on Qdrant, with
structured filters. It embeds queries through the team's embedding API only (no local
model), so it fits the 4 GB RAM / 2 CPU server. Python 3.10+.

```python
from retrieval.service import create_service
from retrieval.contract import SearchRequest, Filters

service = create_service()          # create once, reuse
response = service.search(SearchRequest(
    query="machine learning engineer",
    mode="hybrid",                  # "semantic" | "lexical" | "hybrid" (default)
    top_k=10,
    filters=Filters(location=["تهران"], work_mode=["remote"])))

for hit in response.hits:
    print(hit.ad_id, round(hit.score, 3), hit.payload.get("role_normalized"))
```

Smoke test from `core/`: `python -m retrieval.service "nlp engineer"`

## Contract (`contract.py`, `interface.py`)

Every retriever implements `Retriever.search(SearchRequest) -> SearchResponse`.

| `SearchRequest` | |
|---|---|
| `query` | text, Persian or English |
| `mode` | `semantic`, `lexical` or `hybrid` (default `hybrid`) |
| `top_k` | 1 to 100, default 10 |
| `filters` | optional `Filters`, below |

`SearchResponse` = `hits` (`Hit`: `ad_id`, `score`, `payload` = the full ad), `mode`, `took_ms`.
`ad_id` is the ad's `document_id`. Scores of different modes are not comparable.

### Filters (`filters.py`)

All filters run inside Qdrant on the payload, before ranking. They combine with AND.

| Filter | Payload field | Rule |
|---|---|---|
| `location`, `domain`, `seniority`, `work_mode`, `employment_type` | same name | value is in the given list |
| `salary_min` | `salary_min` | ad value >= given number |
| `experience_years_max` | `experience_years_min` | ad value <= given number |
| `collected_after` | `collected_at` | on or after the date |
| `include_expired` | `is_expired` | default `False`: expired ads are hidden (ads without the field are kept) |

An ad that lacks a filtered field does not match that filter.

## How the search works

**Semantic** (`multivector.py`). Each ad has two 4096-dim cosine vectors made by
`core/embedding`: `structured` (role, seniority, domain, skills, tools) and `text` (ad body).
The query is embedded once with `qwen3-embedding-8b`, using the instruction prefix
`Instruct: Given a job search query, retrieve relevant job ads\nQuery: <text>`, and searched in both
vectors. The two lists are merged by weighted sum of min-max scores, `w_first=0.5` (equal weight;
not tuned). Query vectors are not cached: every semantic or hybrid search calls the API.

**Lexical** (`lexical.py`). BM25 as a Qdrant sparse vector (`sparse`, IDF applied by Qdrant,
`k1=1.2`, `b=0.75`). Tokens are hashed (crc32) to sparse indexes. Persian is normalised
(Arabic ي/ك to ی/ک, ZWNJ to space, Persian and Arabic digits to ASCII, diacritics removed).
There is no stemming. Indexed text: `role_normalized`, `text`, `skills_required`,
`skills_preferred`, `tools`, `ai_skills`, `soft_skills`.

**Hybrid** (`hybrid.py`). Takes 50 candidates from semantic and from lexical and merges them:

| Parameter | Value | Where |
|---|---|---|
| fusion | `weighted` (min-max normalised scores, a missing ad scores 0) | `service.py` |
| `w_semantic` | **0.6** (lexical gets 0.4) | `hybrid.py` `WEIGHT_SEMANTIC`, `service.py` |
| `candidates` | 50 per method | `hybrid.py` |
| RRF (`fusion="rrf"`, `rrf_k=60`) | available, not used | `hybrid.py` |

## Quality (28 queries, 203 ads, K=10)

`eval/eval_queries.json`: 19 English and 9 Persian queries, 6 with filters. Relevant ads are
chosen by a rule per query (for example "role contains NLP"), so labels are approximate.
Numbers from `python -m retrieval.tune`:

| Setting | Recall@10 | Precision@10 | MRR@10 |
|---|---|---|---|
| semantic only | 0.580 | 0.679 | 0.908 |
| lexical only | 0.451 | 0.604 | 0.875 |
| RRF k=5 (best RRF) | 0.586 | 0.689 | 0.920 |
| RRF k=60 | 0.535 | 0.661 | 0.868 |
| weighted w=0.5 | 0.603 | 0.700 | 0.905 |
| **weighted w=0.6 (chosen)** | **0.604** | **0.700** | **0.964** |
| weighted w=0.8 | 0.586 | 0.689 | 0.955 |

Weights 0.5 to 0.8 form a flat, stable range, so 0.6 does not depend on one lucky query.
Recall@10 is capped for queries with more than 10 relevant ads (up to 26), so compare methods
with Precision and MRR. Re-tune when the data grows far beyond 203 ads.

```
python -m retrieval.evaluate    # all modes, per language and filter group, latency
python -m retrieval.tune        # RRF k and weight sweep
```

## Resources (laptop, `taskset -c 0,1`, Qdrant local mode, 203 ads)

| | |
|---|---|
| RAM, peak of the process | 201 MB |
| Qdrant data on disk | 16.2 MB |
| search with a known query vector, median / p95 | semantic 33 / 52 ms, lexical 17 / 22 ms, hybrid 70 / 95 ms |
| embedding API call (new query), median / p95 | 2286 / 4930 ms |
| typical new hybrid query | about 2.4 s, 97% of it is the embedding API |

Measure again on the server with `taskset -c 0,1 python -m retrieval.measure`. It calls the embedding API
and reads the local `./qdrant_local` database (it has no `--url` option).
Vectors are stored with `on_disk=True`: 100k ads need about 3.3 GB of vectors, which does not fit in
4 GB RAM otherwise.

## Setup

Install from the repository root (`requirements-dev.txt` adds `pytest`):

```
pip install -r core/retrieval/requirements.txt
```

Run everything else from `core/`.

| Environment variable | Meaning |
|---|---|
| `EMBEDDING_API_KEY` | key of the embedding API (in `.env` in the project root, never in git) |
| `QDRANT_URL` | server URL. If unset, a local database in `./qdrant_local` is used |
| `QDRANT_API_KEY` | only if Qdrant requires a key |
| `QDRANT_COLLECTION` | collection name, default `jobs` |

Load vectors made by `core/embedding` (`out/vectors.jsonl`):

```
python -m retrieval.load_vectors ../out/vectors.jsonl                           # local ./qdrant_local
python -m retrieval.load_vectors ../out/vectors.jsonl --url http://localhost:6333
```

`load_vectors` stops if the collection already exists. Pass `--recreate` to **delete and re-create** it.
It reads the file twice (validation and BM25 statistics, then upsert) and sends 64 points per
upsert (`--batch-size`), so the loader does not hold the whole file in memory. An invalid line stops
the run before the collection is touched. If an upload fails part way, run again with `--recreate`.
Input lines are the `core/embedding` output: `point_id`, `vectors.structured`, `vectors.text`, `payload`. The collection has the dense
vectors `structured` and `text` (4096, cosine, `on_disk`), the sparse vector `sparse` (BM25),
and payload indexes for the filter fields. The embedding model of the query must match the
documents: changing it needs a new collection and a full re-embed.

## Tests

```
pytest retrieval/test_retrieval.py
```

26 tests, no network and no API key: Persian tokenisation, RRF and weighted fusion, every
filter in both fusion modes, empty query, expired ads, loading plus multi-vector search,
batched loading, and the `core/embedding` sample output.

## Files

| File | Purpose |
|---|---|
| `service.py` | entry point `create_service()`, picks the retrievers by collection layout |
| `contract.py`, `interface.py` | request/response models and the `Retriever` base class |
| `multivector.py`, `lexical.py`, `hybrid.py`, `filters.py` | the search itself |
| `api_embedder.py` | query embedding through the API |
| `load_vectors.py` | load `vectors.jsonl` into Qdrant |
| `evaluate.py`, `tune.py`, `measure.py`, `eval/` | quality, tuning and resource measurement |
| `semantic.py`, `dev_demo.py`, `mock.py` | old layout (one 768-dim `dense` vector, local Gemma model), kept for reference. Do not use on the server. `create_service()` never loads Gemma; it raises an error on a collection without `structured` + `text`. `mock.py` is a fake retriever for development |

## Known limits

- A new query waits for the embedding API (about 2 s). If the API fails, semantic and hybrid
  searches fail too; `lexical` mode still works without it.
- No stemming for Persian; lexical search matches exact normalised words.
- Evaluation is small (28 queries, 203 ads) and its labels come from rules.
- Search load on the server (queries per second, CPU) has not been measured yet.
