# Chat API (`core/api`) and chat interface (`frontend/`)

MVP of the Fanoos chat: a user sends a question, the API asks the RAG pipeline,
and the answer is shown together with the job ads it is based on (sources).

```
browser (frontend/)  ->  Nginx  ->  chat API (core/api)  ->  RAG pipeline  ->  Retrieval -> Reranking
```

## Status

| Item | State |
|------|-------|
| Chat API, sessions and history (SQLite), error handling | Done, 16 tests passing |
| Chat interface (RTL, responsive, loading, errors, sources) | Done, checked end to end with a simulated browser |
| Connection to the real RAG service | Ready (`API_RAG_MODE=http`), pending the RAG owner's confirmation of the contract below |
| Resume upload API | Not included in this MVP |
| Live test with the real RAG | Pending: RAG is not available yet; a built-in mock RAG is used meanwhile |

## Files

| File | Purpose |
|------|---------|
| `main.py` | The API: routes, validation, one standard error format |
| `asgi.py` | Entry point used by uvicorn |
| `settings.py` | Settings from environment variables (nothing hardcoded) |
| `db.py` | Sessions and messages in SQLite |
| `rag_client.py` | Connection to RAG: `HttpRagClient` (real) and `MockRagClient` (development) |
| `tests/test_api.py` | Tests with a fake RAG and a local HTTP server |
| `../../frontend/` | Static chat page (`index.html`, `style.css`, `app.js`), no build step |

## Run locally

From the repository root:

```
pip install -r core/api/requirements.txt
uvicorn core.api.asgi:app --port 8000
```

Open `http://127.0.0.1:8000`. The API also serves the `frontend/` folder, so
this one command runs the whole MVP. API docs: `http://127.0.0.1:8000/api/docs`.

Without any setting the API uses the **mock RAG**, which searches a few built-in
ads (or the ads file given in `API_MOCK_ADS_PATH`). Its answers say that they
are test answers.

## Settings

| Variable | Meaning | Default |
|----------|---------|---------|
| `API_RAG_MODE` | `mock` or `http` | `mock` |
| `API_RAG_BASE_URL` | Base URL of the RAG service | none (required for `http`) |
| `API_RAG_ENDPOINT` | Path of the answer endpoint | `/answer` |
| `API_RAG_API_KEY` | Optional bearer token for RAG | none |
| `API_RAG_TIMEOUT` | Seconds to wait for RAG | `60` |
| `API_DB_PATH` | SQLite file | `chat_sessions.sqlite3` |
| `API_HISTORY_TURNS` | Previous messages sent to RAG | `6` |
| `API_MAX_MESSAGE_CHARS` | Longest accepted message | `2000` |
| `API_SESSION_TTL_DAYS` | Sessions older than this are deleted at startup | `7` |
| `API_CORS_ORIGINS` | Allowed origins, comma-separated (empty = none) | empty |
| `API_FRONTEND_DIR` | Folder served at `/` | `<repo>/frontend` |
| `API_MOCK_ADS_PATH` | `.jsonl` of ads for the mock RAG | none |

Values can be placed in `/core/.env` (never commit it). Do not commit the
`*.sqlite3` database files either.

## API

All routes are under `/api`. Errors always look like
`{"error": {"code": "...", "message": "..."}}`.

| Method and path | Purpose |
|-----------------|---------|
| `GET /api/health` | Liveness check |
| `POST /api/sessions` | Create an empty session |
| `GET /api/sessions/{id}/messages` | Conversation history |
| `DELETE /api/sessions/{id}` | Delete a session |
| `POST /api/chat` | Ask a question |

`POST /api/chat`

```json
{"message": "ML engineer with PyTorch", "session_id": null}
```

`session_id` is optional; when it is missing a new session is created.

```json
{
  "session_id": "3f2c...",
  "message_id": 12,
  "answer": "text of the answer",
  "sources": [
    {"id": "job_123", "title": "Machine Learning Engineer", "organization": "Acme",
     "location": "Tehran", "snippet": "first 240 characters of the ad", "score": 0.91}
  ],
  "latency_ms": 840.2
}
```

| Status | `code` | Meaning |
|--------|--------|---------|
| 404 | `session_not_found` | Unknown session id |
| 422 | `invalid_request`, `message_too_long` | Bad request body |
| 504 | `rag_timeout` | RAG did not answer in time |
| 502 | `rag_unavailable`, `rag_bad_response` | RAG is down or answered with an invalid body |
| 500 | `internal_error` | Unexpected error |

When RAG fails, nothing is stored for that exchange, so the user can retry
without duplicate messages.

## Contract with the RAG service (to be confirmed with the RAG owner)

The API calls `POST {API_RAG_BASE_URL}{API_RAG_ENDPOINT}`:

```json
{"query": "user question", "session_id": "3f2c...",
 "history": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}],
 "top_k": 5}
```

and expects:

```json
{"answer": "text", "sources": [
  {"id": "job_123", "title": "...", "organization": "...", "location": "...",
   "snippet": "...", "score": 0.91}]}
```

Sources may also be the output items of the reranking module
(`{"id", "rerank_score", "payload": {...}}`); the API converts both shapes.
If the real RAG needs a different shape, only `rag_client.py` changes.

## Deployment on the server (Ubuntu, 4 GB RAM, 2 cores)

1. Install the API: `pip install -r core/api/requirements.txt`.
2. Run it with two workers (about 120 MB of memory in total in our test):

   ```
   uvicorn core.api.asgi:app --host 127.0.0.1 --port 8000 --workers 2
   ```

   Keep it alive with a systemd service (or any process manager).
3. Serve `frontend/` with Nginx and proxy `/api/` to the API. Use
   `frontend/nginx.conf.example` as a starting point.
4. Heavy work (retrieval, reranking, the language model) stays inside the RAG
   service. The chat API itself does almost no computation.

## Resource usage (measured with the mock RAG)

- Memory: about 25 MB for the parent process and about 48 MB for each of the
  two workers.
- Latency of the API itself: about 4 ms per request. The real latency of a
  chat answer will be dominated by RAG (retrieval, reranking and generation).
- Disk: the SQLite file grows by a few hundred bytes per message.

## Tests

```
pip install httpx
python -m unittest core.api.tests.test_api -v
```

No network and no key are needed.

## Known limits of this MVP

- No user accounts: a session is identified only by its random id, kept in the
  browser. Anyone who knows an id can read that session.
- No rate limiting. Put it in Nginx (`limit_req`) before opening the site to
  the public.
- Resume upload is not implemented.
