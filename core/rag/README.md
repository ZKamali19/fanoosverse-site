# RAG Pipeline (`core/rag`)

Takes a user question, finds job ads, asks an LLM (through the AvalAI API) to answer
using only those ads, and returns the answer with the ads it used as sources.
No language model runs on our server; the LLM is always an external API call.

## How a question flows

1. `retriever_client` finds ads (the mock, or `core/retrieval` through `retrieval_adapter`).
2. An optional reranker (`core/reranking`, through `reranker_adapter`) reorders them.
   When it is on, a bigger pool (4 x `top_k`, at most 40) is fetched first, and only `top_k` are kept.
3. `context_builder` cleans and shortens the ads and puts the ad id in front of each one.
4. `llm_client` sends the prompts and the context to the LLM, with timeout and retry.
5. `pipeline` reads the JSON the model returns, checks the cited ids against the ads
   we really sent, and builds the final response.

## Files

| File | What it does |
|---|---|
| `schemas.py` | Input and output contract |
| `pipeline.py` | `answer_question()`, the function that does the whole job and never raises |
| `server.py` | HTTP service (`POST /answer`) used by the chat API in `core/api` |
| `retriever_client.py` | Retriever interface, mock retriever, `get_retriever()` |
| `retrieval_adapter.py` | Connects `core/retrieval` (hybrid search, falls back to lexical) |
| `reranker_adapter.py` | Connects `core/reranking` |
| `context_builder.py` | Turns ads into the text sent to the LLM |
| `llm_client.py` | AvalAI call with timeout, retry and error types |
| `prompt_loader.py`, `prompts/` | Prompt files (no prompt text lives in the Python code), see `prompts/README.md` |
| `run_samples.py`, `run_real_ads.py` | Sample runs that write the reports |
| `reports/` | Sample run, real-ads run, resource and cost report |
| `tests/` | Automated tests (no network, no API key) |

## Setup

```
pip install -r core/rag/requirements.txt
pip install -r core/retrieval/requirements.txt     # only when RAG_RETRIEVER=retrieval
cp core/rag/.env.example core/rag/.env
```

Put the AvalAI key in `core/rag/.env`. Never commit `.env`.

| Variable | Meaning | Default |
|---|---|---|
| `RAG_RETRIEVER` | `mock` (fake ads) or `retrieval` (core/retrieval) | `mock` |
| `RAG_RETRIEVAL_MODE` | `hybrid`, `semantic` or `lexical`; if it fails the adapter retries with `lexical` | `hybrid` |
| `RAG_USE_RERANKER` | `true` to reorder ads with core/reranking (it has its own settings) | `false` |
| `RAG_LLM_API_KEY` | AvalAI key | none (required) |
| `RAG_LLM_BASE_URL` | API address | `https://api.avalai.ir/v1` |
| `RAG_LLM_MODEL` | One model name | `gpt-4o-mini` |
| `RAG_LLM_TIMEOUT` | Seconds per request | `30` |
| `RAG_LLM_MAX_RETRIES` | Retries for temporary errors | `3` |
| `RAG_LLM_MAX_TOKENS` | Max tokens in the answer | `800` |
| `RAG_PRICE_INPUT_PER_M`, `RAG_PRICE_OUTPUT_PER_M`, `RAG_PRICE_UNIT` | Only used for the cost line in the report | empty |

With `RAG_RETRIEVER=retrieval` the Qdrant and embedding settings of `core/retrieval` apply
(`QDRANT_URL`, `QDRANT_COLLECTION`, `EMBEDDING_API_KEY`).

## Run as a service and connect the chat API

```
RAG_RETRIEVER=retrieval uvicorn core.rag.server:app --host 127.0.0.1 --port 9000
API_RAG_MODE=http API_RAG_BASE_URL=http://127.0.0.1:9000 uvicorn core.api.asgi:app --port 8000
```

`GET /health` answers `{"status": "ok"}`. Use the same model and Qdrant collection as the documents were embedded with.

## Contract

### HTTP (what `core/api/rag_client.py` calls)

`POST /answer` with `{"query", "session_id", "history", "top_k"}`. `session_id` and `history`
are accepted but not used yet (no conversation memory). Extra fields are ignored.

```json
{"answer": "text with [job_id] citations", "status": "success",
 "sources": [{"id": "job_123", "title": "...", "organization": "...", "location": "...",
              "snippet": "first 240 characters", "score": 0.91, "url": null}]}
```

| Situation | HTTP | Body |
|---|---|---|
| Answer found | 200 | answer and sources, `status` is `success` |
| Ads do not contain the answer, or nothing was retrieved | 200 | `status` is `insufficient_info`, `sources` is empty |
| Empty query | 422 | `{"error": {"code": "invalid_request", ...}}` |
| LLM timeout | 504 | `{"error": {"code": "llm_timeout", ...}}` |
| Retrieval failed, LLM unavailable, bad LLM answer, context too large | 502 | error code in the body |
| Unexpected error | 500 | `internal` |

### Python

```python
from core.rag.pipeline import answer_question
from core.rag.schemas import RAGRequest

response = answer_question(RAGRequest(query="...", top_k=5))
```

`answer_question` never raises. Failures come back as `status="error"` with `error.code`
(`retrieval_failed`, `llm_timeout`, `llm_unavailable`, `llm_bad_response`, `context_too_large`, `internal`).
`RAGResponse` also has `usage` (input and output tokens).

## How the answer is kept grounded

- The system prompt tells the model to use only the given ads, to write the ad id after
  every claim, to copy names and numbers exactly, and to say so when information is missing.
- The model answers in JSON with `enough_info`, `answer` and `cited_ids`.
- The pipeline removes any cited id that was not in the ads we sent. If no valid
  citation is left, the response is an error. Links come from our own data, never from the model.
- Every `[id]` written inside the answer text must be one of the ads that were sent to the model. If one is not,
  the response is an error (`llm_bad_response`), never `success`.
- If nothing is retrieved, the LLM is not called at all, so no tokens are spent.

## What was tested

- 53 automated tests (`python -m pytest core/rag/tests -q`), with a fake LLM and fake services:
  pipeline paths, citation checks, retry and error handling of the LLM client, context builder,
  prompts, both adapters, the HTTP service.
- Sample runs with the real LLM: `reports/sample_run.md` (mock ads) and `reports/real_ads_run.txt`
  (203 real Persian ads, simple word-overlap search). All citations were checked against the retrieved ads.
- End to end with real services: `core/retrieval` on a local Qdrant with the 3 sample ads from
  `core/embedding/examples`, real LLM call, answer with correct sources.
- End to end through the chat API (`core/api` with `API_RAG_MODE=http`) to this service, with the mock retriever.
- Full chain with live services: lexical search on a local Qdrant (3 sample ads), live `core/reranking`
  (`qwen3-rerank` on AvalAI) and the live LLM. The scores became reranker scores and all citations were valid.

## Known gaps

- The embedding API (`apiex.cloud`) could not be reached from the developer's network (timeouts with and
  without a VPN), so `hybrid` and `semantic` search with real query embeddings were not tested live. The adapter
  then falls back to `lexical` search (covered by tests) and skips semantic search for 60 seconds after a failure.
  Please check `hybrid` once on the server.
- The ads have no link field, so `url` is `null`. Also `normalize_source` in `core/api/rag_client.py` drops `url`,
  so a link would not reach the chat page even if it existed.
- `session_id` and `history` are accepted but not used.
- Context limits are in characters, not tokens (Persian text uses many tokens per word).

## Tests and reports

```
python -m pytest core/rag/tests -q
python -m core.rag.run_samples
python -m core.rag.run_real_ads
```

The first one needs no API key. The other two make real API calls (a few thousand tokens in total).

## Cost

AvalAI returns the cost of every answer (`estimated_cost`) and `run_samples` prints it. The reported costs match
0.30 USD per million input tokens and 1.20 USD per million output tokens for `deepseek-v4.1-flash`
(worked out from the reported cost of one call; check the price in the AvalAI panel).

- `run_samples`: 7 calls, about 3000 input and 850 output tokens, 0.0013 to 0.002 USD in total.
- One question with 3 real Persian ads: about 2000 input and 900 output tokens, about 0.0017 USD
  (about 490 toman at the 293850 toman per USD that AvalAI reported). 1000 such questions cost about 1.7 USD.
- The output tokens seem to include the reasoning tokens of the model, so output is most of the cost.
- Reranking and embedding calls are billed by their own APIs and are not included.

See `reports/RESOURCE_REPORT.md`.
