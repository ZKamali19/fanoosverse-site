# RAG Pipeline (`core/rag`)

Takes a user question, finds job ads, asks an LLM (through the AvalAI API) to answer
using only those ads, and returns the answer with the ads it used as sources.
No language model runs on our server; the LLM is always an external API call.

## How a question flows

1. `retriever_client` finds ads for the question (top_k of them).
2. An optional reranker can reorder them.
3. `context_builder` cleans and shortens the ads and puts the ad id in front of each one.
4. `llm_client` sends the system prompt and the context to the LLM, with timeout and retry.
5. `pipeline` reads the JSON the model returns, checks the cited ids against the ads
   we really sent, and builds the final response.

## Files

| File | What it does |
|---|---|
| `schemas.py` | Input and output contract (the chat backend uses this) |
| `pipeline.py` | `answer_question()`, the one function the backend calls |
| `retriever_client.py` | Retriever interface and a mock retriever for testing |
| `context_builder.py` | Turns ads into the text sent to the LLM |
| `llm_client.py` | AvalAI call with timeout, retry and error types |
| `prompt_loader.py` | Reads prompt files from `prompts/` |
| `prompts/system.md`, `prompts/user_template.md` | Prompts (no prompt text lives in the Python code) |
| `run_samples.py`, `run_real_ads.py` | Sample runs that write the reports |
| `reports/` | Output of the sample runs |
| `tests/` | Automated tests (no real LLM calls) |

## Setup

```
pip install -r core/rag/requirements.txt
cp core/rag/.env.example core/rag/.env
```

Then put the AvalAI key in `core/rag/.env`. Never commit `.env`.

| Variable | Meaning | Default |
|---|---|---|
| `RAG_RETRIEVER` | `mock` is the only mode wired for now | `mock` |
| `RAG_LLM_API_KEY` | AvalAI key | none (required) |
| `RAG_LLM_BASE_URL` | API address | `https://api.avalai.ir/v1` |
| `RAG_LLM_MODEL` | One model name | `gpt-4o-mini` |
| `RAG_LLM_TIMEOUT` | Seconds per request | `30` |
| `RAG_LLM_MAX_RETRIES` | Retries for temporary errors | `3` |
| `RAG_LLM_MAX_TOKENS` | Max tokens in the answer | `800` |
| `RAG_PRICE_INPUT_PER_M`, `RAG_PRICE_OUTPUT_PER_M`, `RAG_PRICE_UNIT` | Only used for the cost line in the report | empty |

## Contract with the chat backend

```python
from core.rag.pipeline import answer_question
from core.rag.schemas import RAGRequest

response = answer_question(RAGRequest(query="...", top_k=5))
```

`answer_question` never raises. Every failure comes back as a response with `status="error"`.

Request: `query` (text, not empty) and `top_k` (1 to 10, default 5).

Response example:

```json
{
  "status": "success",
  "answer": "The role needs FastAPI and Docker [mock_001].",
  "sources": [
    {"document_id": "mock_001", "role_title": "Python Backend Developer",
     "url": "https://example.com/jobs/mock_001", "score": 1.0}
  ],
  "usage": {"input_tokens": 382, "output_tokens": 72},
  "error": null
}
```

| `status` | Meaning |
|---|---|
| `success` | Answer is based on the ads, `sources` is not empty |
| `insufficient_info` | The ads do not contain the answer (or nothing was retrieved). `sources` is empty |
| `error` | Something failed, see `error.code` and `error.message` |

Error codes: `retrieval_failed`, `llm_timeout`, `llm_unavailable`, `llm_bad_response`,
`context_too_large`, `internal`.

## How the answer is kept grounded

- The system prompt tells the model to use only the given ads, to write the ad id after
  every claim, to copy names and numbers exactly, and to say so when information is missing.
- The model answers in JSON with `enough_info`, `answer` and `cited_ids`.
- The pipeline removes any cited id that was not in the ads we sent. If no valid
  citation is left, the response is an error. Links come from our own data, never from the model.
- If nothing is retrieved, the LLM is not called at all, so no tokens are spent.

## What other modules must provide

- **Retrieval** (`core/retrieval`): an object with
  `search(query: str, top_k: int) -> list[RetrievedAd]`. Fields of `RetrievedAd`:
  `document_id`, `text`, `role_title`, `organization`, `location`, `url`, `score`.
  Raise `RetrievalError` on failure. Replace the real branch in `get_retriever()`.
- **Reranking** (`core/reranking`): a function `rerank(query, ads) -> ads` that keeps the
  ad fields and returns them in the new order. Pass it as the `reranker` argument of
  `answer_question`. If it fails, the pipeline keeps the original order.

## Known gaps

- Real retrieval and reranking are not connected yet. All tests use the mock or a simple
  word-overlap search over `main-processed-v3.jsonl`.
- Ads in the sample data have no link field, so `url` is `None` for them. We need to know
  where the real link is stored.
- Context limits are in characters, not tokens (Persian text uses many tokens per word).

## Tests and reports

```
python -m pytest core/rag/tests -q
python -m core.rag.run_samples
python -m core.rag.run_real_ads
```

The first one needs no API key. The other two make real API calls (a few thousand tokens
in total). See `reports/sample_run.md` and `reports/real_ads_run.txt`.

## Cost

Measured with `deepseek-v4.1-flash`: the 7 API calls in `run_samples` used about
3000 input and 800 output tokens, roughly 0.0009 USD using reference prices of
0.15 / 0.60 USD per million tokens. These prices come from public listings, not from
the AvalAI panel, so check the real price before relying on the number.