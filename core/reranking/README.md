# Reranking Module (`core/reranking`)

Second-stage ranking for the Fanoos RAG pipeline. After the Retrieval service
returns the first set of candidate job ads, this module asks an **external
rerank API** to score every ad against the user query, then returns the same
ads in the new order.

```
user query -> Retrieval (top 50) -> Reranking (this module) -> top 5 -> RAG
```

No model runs locally. The module only sends text to an API, so its memory and
CPU usage are negligible on the 4 GB / 2-core server.

## Status

| Item | State |
|------|-------|
| Data contracts, config, API client, reranking logic | Done |
| Unit tests (no network, no API key needed) | Done, 18 tests passing |
| Optional component | Disabled by default (`RERANKER_ENABLED=false`); never interrupts Retrieval |
| Live connection to the external API | Checked by hand once: `qwen3-rerank` on AvalAI (`https://api.avalai.ir/v1/rerank`) answered a 3-document test correctly and the client reads its response shape. A full evaluation and a production check are still pending |
| Text fields used to represent an ad | Matched to the sample vector files (`payload` keys); to be confirmed against the real Retrieval output |
| Evaluation script and sample queries | Done (`evaluation/evaluate.py`); real numbers pending live API and real Retrieval output |
| Resource usage and cost report | Pending: needs live API |

## Files

| File | Purpose |
|------|---------|
| `models.py` | Input and output data contracts (pydantic) |
| `config.py` | Settings read from environment variables |
| `client.py` | HTTP client: timeout, retry with backoff, error classification |
| `reranker.py` | Main logic and the entry points used by the RAG pipeline |
| `tests/test_reranker.py` | Unit tests using a fake client |
| `evaluation/sample_queries.json` | Sample queries with relevance criteria |
| `evaluation/evaluate.py` | Before/after comparison (nDCG, MRR, Precision) and resource usage |
| `.env.example` | Names of all settings (no secrets) |

## Setup

Requirements: Python 3.10+, `pydantic` v2. `python-dotenv` is optional.

Settings are read from `/core/.env` (never commit this file) or from real
environment variables. See `.env.example`.

| Variable | Meaning | Default |
|----------|---------|---------|
| `RERANKER_ENABLED` | Turns reranking on. When false, the original Retrieval order is returned and the API is never called | `false` |
| `RERANKER_API_KEY` | API key. If empty, inherited from `EXTRACTOR_API_KEY` only when the base URL is the same | none |
| `RERANKER_BASE_URL` | Provider base URL | inherited from `EXTRACTOR_BASE_URL` |
| `RERANKER_MODEL` | Rerank model name | none (required) |
| `RERANKER_ENDPOINT_PATH` | Path appended to the base URL | `/rerank` |
| `RERANKER_TIMEOUT` | Seconds to wait for one call | `30` |
| `RERANKER_MAX_RETRIES` | Extra attempts after a transient failure | `3` |
| `RERANKER_BACKOFF_SECONDS` | First wait between attempts, doubled each time | `1` |
| `RERANKER_TOP_N_INPUT` | How many retrieved ads are sent to the API | `50` |
| `RERANKER_TOP_N_OUTPUT` | How many ads are returned | `5` |
| `RERANKER_TEXT_FIELDS` | Comma-separated payload fields used as ad text, in order | `role_normalized,seniority,domain,work_mode,location,skills_required,skills_preferred,tools,text` |

The key is never written in code and is hidden from `repr()` and logs.

## Interface

### Input (`RerankRequest`)

```json
{
  "query": "python backend developer in Tehran",
  "results": [
    {"id": "job_123", "score": 0.83, "payload": {"role_normalized": "...", "...": "..."}}
  ],
  "top_n_input": 50,
  "top_n_output": 5
}
```

- `results` must be ordered best-first, as returned by Retrieval.
- The ad identifier may be named `id`, `point_id` or `ad_id` (the Retrieval service returns `ad_id`); it may be a string or an integer. The value is returned unchanged in the output field `id`.
- `top_n_input` and `top_n_output` are optional and override the configured defaults.

### Output (`RerankResponse`)

```json
{
  "query": "python backend developer in Tehran",
  "results": [
    {"id": "job_123", "rank": 1, "rerank_score": 0.97,
     "retrieval_score": 0.83, "payload": {"...": "unchanged"}}
  ],
  "model": "rerank-model-name",
  "latency_ms": 412.5,
  "fallback_used": false,
  "fallback_reason": ""
}
```

The ad `id` and `payload` are copied unchanged. Both the old and the new score
are kept so that quality can be compared before and after reranking.

### Usage from the RAG pipeline

```python
from core.reranking.reranker import rerank_results

response = rerank_results(
    query="python backend developer",
    results=retrieval_output,   # list of {"id", "score", "payload"}
    top_n_output=5,
)
for ad in response["results"]:
    print(ad["rank"], ad["id"], ad["rerank_score"])
```

For typed access use `Reranker().rerank(RerankRequest(...))` directly.

### Converting Qdrant results

Retrieval hits from `client.query_points(...)` are Qdrant objects, but the
module expects plain dicts. Convert them like this:

```python
results = [
    {"id": hit.id, "score": hit.score, "payload": hit.payload}
    for hit in response.points
]
```

`hit.id` is the `point_id` stored when the vectors were loaded. A missing
`score` or `payload` (`None`) is accepted and treated as `0.0` and `{}`.

### Output of the Retrieval service (`ad_id`)

The Retrieval service returns each result as `ad_id`, `score` and `payload`.
This is accepted as it is (the formats with `id` or `point_id` still work):

```python
results = [
    {"ad_id": "ad-1", "score": 0.85, "payload": {"role_normalized": "Data Analyst", "text": "..."}},
    {"ad_id": "ad-2", "score": 0.40, "payload": {"role_normalized": "ML Engineer", "text": "..."}},
]
response = rerank_results("data analyst with SQL", results)
# response["results"][0] -> {"id": "ad-2", "rank": 1, "rerank_score": 0.9,
#                            "retrieval_score": 0.4, "payload": {...}}
```

The identifier value (`ad-1`, `ad-2`) is never changed; in the output it is
always found under `id`.

## Error handling

| Situation | Behaviour |
|-----------|-----------|
| Network error, timeout, HTTP 408/409/425/429, HTTP 5xx | Treated as transient: retried with exponential backoff (honours `Retry-After`, max wait 30 s) |
| HTTP 400/401/402/403/404, missing settings, unexpected response format | Treated as fatal: not retried |
| Empty `results` list from the API | Treated as a transient failure (retried), then fallback |
| Any failure after retries, or any unexpected error inside the module | **Fallback**: the original Retrieval order is returned (cut to `top_n_output`), `fallback_used` is `true` and `fallback_reason` tells why (`api_error:<kind>`, `empty_results`, `no_text`, `unexpected_error`), so the RAG pipeline never breaks |
| Ad with no usable text (empty payload) | Not sent to the API (it rejects empty texts); it is appended after the scored ads with `rerank_score` 0. If no ad has text: fallback with `fallback_reason="no_text"` |
| `RERANKER_ENABLED` is not true | Fallback with `fallback_reason="disabled"`; no API call is made |
| Invalid input to `rerank_results()` | Original order is returned with `fallback_reason="invalid_input"`; the function never raises |

Construct `Reranker(fallback_on_error=False)` to raise `RerankError` instead.
The failure is always logged under the logger name `fanoos.reranking`.

## Provider notes: AvalAI (`qwen3-rerank`)

- Use `RERANKER_BASE_URL=https://api.avalai.ir/v1` and `RERANKER_MODEL=qwen3-rerank`.
  The address `https://api.avalapis.ir/v1` is meant for servers inside Iran;
  in a first test its `/rerank` route answered with a gateway timeout (504), so
  check it again from the server before using it.
- The response is `{"data": [{"index", "relevance_score"}], "usage": {...},
  "estimated_cost": {...}}`. The client reads `data` (or `results`) and records
  the reported tokens and cost in `RerankClient.usage`; the evaluation script
  prints them.
- The reported cost matched the published rate of 0.1 USD per million input
  tokens (67 tokens cost 0.0000067). The exact model size behind
  `qwen3-rerank` is not published.
- The key of this service is separate from the `EXTRACTOR_` key, so set
  `RERANKER_API_KEY` explicitly in `/core/.env`.

## Assumed provider API

The client assumes a Cohere/Jina-style endpoint:

- Request: `POST {base_url}{endpoint_path}` with `{"model", "query", "documents", "top_n"}`
- Response: `{"results": [{"index": int, "relevance_score": float}]}`

If the chosen provider differs, only `RerankClient._parse()` and the payload
built in `RerankClient.rerank()` need to change.

## Resource notes

- No local model, no GPU, no large dependencies (the client uses the standard library).
- Each ad is converted to a short text, truncated to 2000 characters, to limit
  the tokens billed by the provider.
- Cost and latency scale with `RERANKER_TOP_N_INPUT`. Measured figures will be
  added here after the live evaluation.

## Evaluation

`evaluation/evaluate.py` compares the ranking before and after reranking with
nDCG@k, MRR and Precision@k, and prints resource usage (API calls, documents
and characters sent, average latency).

```
# With real Retrieval output (preferred): a JSON list of {"query", "results"}
python -m core.reranking.evaluation.evaluate --runs retrieval_runs.json

# First look using an ads file; "before" order is a keyword stand-in
python -m core.reranking.evaluation.evaluate --ads path/to/ads.jsonl

# Check that the script works without an API key (numbers are meaningless)
python -m core.reranking.evaluation.evaluate --ads path/to/ads.jsonl --offline
```

An ad counts as relevant for a query when every field listed in its
`criteria` contains at least one of the listed substrings. These criteria are
provisional and must be checked against the real field values, or replaced
with explicit `relevant_ids`. A JSON report is written to
`evaluation/last_report.json`.

## Tests

From the repository root:

```
python -m unittest core.reranking.tests.test_reranker -v
```

The tests use a fake client, so they need no network and no API key.
