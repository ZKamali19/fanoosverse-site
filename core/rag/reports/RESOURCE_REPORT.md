# Resource and cost report

Measured on a laptop (Ubuntu, Python 3.14) with model `deepseek-v4.1-flash` through AvalAI.
The numbers cover only the RAG pipeline. Retrieval, embedding and reranking are other modules
and are not included.

## Measured

| Item | Value | How it was measured |
|---|---|---|
| Peak RAM | 67.8 MB | `run_samples` (7 real API calls, mock retriever) |
| Time per question | 1.0 to 2.5 s (mock ads), 1.8 to 2.6 s (real Persian ads) | `run_samples`, `run_real_ads` |
| Tokens per question, mock ads | about 440 input, 110 output | 3087 in / 778 out over 7 calls |
| Tokens per question, real Persian ads (3 ads) | about 1900 input, 270 output | first `run_real_ads` run, 5 questions |
| Question with nothing retrieved | 0 tokens, no API call | `chef cooking pizza` test |

## Server limits (4 GB RAM, 2 cores)

- No local model runs. RAM use is small and CPU use is tiny, because almost all of the
  time is spent waiting for the API.
- `answer_question` is a normal blocking function. The chat backend can run several in
  parallel with a small thread pool or a few workers.
- Worst case time for one question: the request timeout is 30 s, and with 3 retries a
  failing API can take about 2 minutes (4 attempts x 30 s, plus about 7 s of waiting).
  The chat backend should set its own timeout above the normal 2 to 3 s and decide whether
  it is fine to wait this long. Lowering `RAG_LLM_MAX_RETRIES` or `RAG_LLM_TIMEOUT` shortens it.

## Cost estimate

AvalAI reports the cost of each answer. The numbers below are those reported costs. They match
0.30 USD per million input tokens and 1.20 USD per million output tokens for `deepseek-v4.1-flash`
(worked out from the reported cost of one call; check the price in the AvalAI panel).

| Case | Cost |
|---|---|
| One run of `run_samples` (7 calls, mock ads) | 0.0013 to 0.002 USD (reported) |
| One question, 3 real Persian ads (about 2000 input and 900 output tokens) | about 0.0017 USD (reported), about 490 toman |
| 1000 such questions | about 1.7 USD, about 490,000 toman |

Output tokens seem to include the reasoning tokens of the model, so output is most of the cost.
Reranking (`qwen3-rerank`) and embedding calls are billed by their own APIs and are not included.
Exchange rate reported by AvalAI: 293850 toman per USD.

## Ways to cut cost

- Lower `top_k` or `MAX_CHARS_PER_AD` in `context_builder.py`.
- Keep `RAG_LLM_MAX_TOKENS` no higher than needed.
- Questions with nothing retrieved already cost nothing.