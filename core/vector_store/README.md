# core/vector_store

Vector Store management and sync layer for Fanoos. Coordinates the flow of
job-ad data from **Supabase PostgreSQL** into the **Qdrant** collection used by
`core/retrieval`, reusing the existing embedding service (`core/embedding`) and
retrieval contract (`core/retrieval`) without duplicating them.

## Architecture

```mermaid
flowchart TD
  subgraph Source["Data source"]
    PG["Supabase PostgreSQL<br/>job_ads / companies / skills / job_skills"]
  end

  subgraph VS["core/vector_store"]
    Settings["settings.py<br/>(env + pass.env)"]
    PGRepo["postgres/repository.py<br/>read-only, keyset pagination, schema verify"]
    Embed["embedding_adapter.py<br/>reuses core/embedding"]
    PB["point_builder.py<br/>reuses core/retrieval/lexical"]
    QRepo["qdrant/repository.py<br/>upsert / update / delete / retrieve"]
    State["sync_state.py<br/>checkpoint + jobs + avgdl"]
    Mgr["manager.py<br/>VectorStoreManager"]
    Admin["admin.py<br/>/api/admin/* FastAPI router"]
  end

  subgraph Sink["Vector store + search"]
    Q["Qdrant Collection 'jobs'<br/>structured + text (dense, 4096, cosine)<br/>+ sparse (BM25/IDF)"]
    Ret["core/retrieval<br/>(unchanged)"]
    Chat["core/api Chat API<br/>(unchanged)"]
  end

  PG --> PGRepo --> Mgr
  Settings --> PGRepo
  Settings --> QRepo
  Settings --> Embed
  Settings --> Admin
  Mgr --> Embed
  Mgr --> PB
  Mgr --> QRepo
  Mgr <--> State
  QRepo --> Q
  Admin --> Mgr
  Q --> Ret --> Chat
```

**Two separate paths** (must stay decoupled):

* **Data Sync** (this module): `Postgres → PostgresRepository → Manager → EmbeddingAdapter → PointBuilder → QdrantRepository → Qdrant`.
* **User Search** (unchanged): `User → Frontend → core/api Chat API → RAG → core/retrieval → Qdrant Search → Ranking → Answer`.

The Vector Store Manager owns data movement; Retrieval owns search; the Chat
API owns the user answer. They never merge into one class.

## Files

| Path | Responsibility |
|------|----------------|
| `settings.py` | Env + `pass.env` loading with strict precedence (real env > pass.env > defaults); production validation |
| `contracts.py` | Internal dataclasses: `JobAdRow`, `PointRecord`, `SyncJob`, `BatchResult`, `SyncPreview`, enums |
| `retry.py` | Exponential backoff + jitter + `Retry-After`; distinguishes transient vs permanent errors |
| `postgres/schema.py` | Read-only schema introspection and verification (no DDL) |
| `postgres/mapping.py` | Supabase row → `JobAdRow` → payload dict (superset of `build_vdb_payload`, adds `is_expired`/`source_url`/`updated_at`) |
| `postgres/repository.py` | psycopg3 read-only repo: keyset pagination on `(updated_at, document_id)`, skill aggregation via `job_skills` join, mini connection pool |
| `qdrant/collection.py` | Verify/create collection with the exact layout `core/retrieval` expects (structured + text + sparse IDF); NEVER auto-deletes |
| `qdrant/repository.py` | Point ops: upsert / set_payload / delete / retrieve / count / scroll / health, with retry |
| `embedding_adapter.py` | Reuses `core/embedding` `EmbeddingClient`, `point_id_for`, `build_embedding_hash`, `build_structured_text`, `build_full_text`. Injectable for tests |
| `point_builder.py` | Reuses `core/retrieval/lexical.doc_sparse` + `document_text`. Stores `embedding_hash` in payload for change detection |
| `sync_state.py` | Atomic JSON-backed checkpoint + job history + `avgdl` + failed-docs queue; restart-recoverable |
| `manager.py` | Orchestrator: full / incremental sync, change detection, reconcile, retry, rebuild_sparse, deletion policy |
| `admin.py` | FastAPI `APIRouter` at `/api/admin/*`; bearer-token auth; rate-limited POST for sensitive ops |
| `logging_setup.py` | JSON structured logs to rotating file + stderr; scrubs DSNs/keys/passwords |
| `requirements.txt` / `requirements-dev.txt` | Standalone-installable deps |

## Install

```bash
pip install -r core/vector_store/requirements.txt
# for tests:
pip install -r core/vector_store/requirements-dev.txt
```

`psycopg[binary]`, `qdrant-client`, `pydantic`, `fastapi` are already used
elsewhere in the project; re-listing them here lets `vector_store` be installed
standalone.

## Configure

1. Copy `.env.example` lines into your repo-root `.env` **or** a `pass.env`
   file (gitignored). Fill in real values only there.
2. Minimal required in production:
   ```env
   DATABASE_URL=postgresql://USER:PASSWORD@HOST:5432/DBNAME
   QDRANT_URL=https://your-qdrant-host
   QDRANT_API_KEY=...
   QDRANT_COLLECTION=jobs
   EMBEDDING_API_KEY=...
   ADMIN_API_TOKEN=...
   VS_ENV=production
   ```
3. In development, leave `QDRANT_URL` empty to use an in-memory Qdrant.
   `VS_ENV` stays `development`.
4. Append `.gitignore.additions` to the repo `.gitignore` so `pass.env`,
   `.vs_state/`, and `logs/vector_store/` are never committed.

Precedence for every variable: **real env var > `pass.env` > default**. An
existing `os.environ` value is NEVER overridden by `pass.env`.

## Run locally

```bash
# In-process admin API (reuses core/api's FastAPI app once the include is added)
cd <repo-root>
uvicorn core.api.asgi:app --reload

# Or run a sync directly from Python:
python -c "
from core.vector_store.settings import load_settings
from core.vector_store.admin import get_manager
from core.vector_store.contracts import SyncMode
m = get_manager()
print(m.ensure_collection())
job = m.sync(SyncMode.INCREMENTAL)
print(job.to_dict())
"
```

## Connect to Supabase

The repository uses `psycopg` (v3) with the libpq connection string in
`DATABASE_URL`. It uses the `postgres` role (BYPASSRLS), matching the
SupabaseLoader convention. RLS is left untouched.

On first run against a new database, verify the schema (read-only):

```python
from core.vector_store.admin import get_manager
print(get_manager()._pg.verify_schema())
```

If the schema mismatches (e.g. the central_database_pipeline layout with JSONB
skill columns and no `job_skills` table), the report lists every problem. The
repository never issues DDL — fix the schema via a reviewed migration first.

## Connect to Qdrant

Set `QDRANT_URL` (and `QDRANT_API_KEY` if your Qdrant requires auth). The
collection is created automatically on first sync with the exact layout
`core/retrieval` expects:

* `structured`: 4096-dim, cosine, `on_disk=True`
* `text`: 4096-dim, cosine, `on_disk=True`
* `sparse`: BM25, IDF modifier (applied by Qdrant at query time)

Payload indexes (`location`, `domain`, `seniority`, `work_mode`,
`employment_type` as KEYWORD; `salary_min`, `experience_years_min` as INTEGER;
`collected_at` as DATETIME; `is_expired` as BOOL) are created via the existing
`core/retrieval.service.create_payload_indexes` — single source of truth.

An existing collection is verified, never auto-deleted. If the structure is
incompatible, sync stops and reports the mismatch.

## Sync operations

| Operation | What it does | When to use |
|-----------|--------------|-------------|
| **Incremental sync** | Keyset-paginate rows with `updated_at > last_checkpoint`; classify each as new / re-embed / payload-only / unchanged; embed only what changed | Default, periodic |
| **Full sync** | Same as incremental but from epoch (every row); still classifies and avoids re-embedding unchanged docs | First load, or after schema/payload changes |
| **Reconcile** | Compare Postgres vs Qdrant id sets; delete Qdrant orphans; queue missing docs for the next sync | Periodic safety net (no `deleted_at` tombstone exists) |
| **Retry failed** | Re-process the failed-docs queue | After a partial sync |
| **Rebuild sparse** | Recompute `avgdl` over the whole corpus and rewrite every point's sparse vector. Requires `confirm=true` | After large bulk changes, or after the first full sync on a fresh collection |

### Change detection

For each fetched row:

1. Compute `new_hash = build_embedding_hash(ad)` (over the 7 structured fields + `text`).
2. Fetch the existing point's payload and read its stored `embedding_hash`.
3. Classify:
   * no existing point → **NEW** (embed + upsert)
   * hash changed → **RE_EMBED** (embed + upsert, replaces vectors + payload)
   * hash same, payload differs (e.g. `is_expired` flipped, salary changed) → **PAYLOAD_ONLY** (`set_payload`, no embedding)
   * hash same, payload same → **UNCHANGED** (skip)

`embedding_hash` is stored in the Qdrant payload (an additive field; does not
break `Hit.payload` or the filter contract).

### Deletion policy

Supabase has **no `deleted_at` / soft-delete column**. Therefore:

* Physical deletes are detected only by **Reconciliation** (Postgres id set vs
  Qdrant id set). Run reconcile periodically.
* `is_expired` flips are detected incrementally (`updated_at` moves) and
  applied as a payload-only update. The existing filter
  `must_not is_expired=True` then hides expired ads from search results.

### Sparse / BM25 note

`avgdl` (corpus mean document length) is baked into each point's sparse weights
by `core/retrieval/lexical.doc_sparse`. IDF is global (Qdrant-side). For
incremental syncs, the persisted `avgdl` from the last full sync / rebuild is
used for new points — a small, acceptable normalization drift. A full
`rebuild_sparse` recomputes `avgdl` from the current corpus and rewrites every
sparse vector. This separation between normal sync and full rebuild is
documented and intentional.

## Admin API

All endpoints under `/api/admin`, require `Authorization: Bearer <ADMIN_API_TOKEN>`.
When the token is unset, every endpoint returns 404 (admin disabled). Long
operations return a `job_id` immediately (HTTP 202); poll
`GET /api/admin/sync/{job_id}`.

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/admin/health` | Postgres / Qdrant / embedding reachability |
| GET | `/api/admin/status` | Counts, last checkpoint, current job |
| GET | `/api/admin/collection` | Collection structure + points count |
| GET | `/api/admin/sync/history` | Recent jobs |
| GET | `/api/admin/sync/{job_id}` | Job detail + per-batch results |
| POST | `/api/admin/sync/preview` | Dry-run estimate |
| POST | `/api/admin/sync` | Start sync (incremental/full) |
| POST | `/api/admin/sync/retry` | Retry failed docs |
| POST | `/api/admin/reconcile` | Reconcile Postgres vs Qdrant |
| POST | `/api/admin/rebuild-sparse` | Recompute avgdl + rewrite sparse (confirm) |
| GET | `/api/admin/logs` | Recent JSON log lines |
| GET | `/api/admin/process-metrics` | CPU/RAM/disk |
| GET | `/api/admin/dashboard` | Read-only HTML status page |

Integration into `core/api`: see `core/api_main_patch.py`. The router is
included with a guarded `try/except` so the chat API still works standalone.

## Run tests

```bash
cd <repo-root>
pytest core/vector_store/tests -v
```

Tests are fully mock/in-memory (per project decision): in-memory Qdrant, a fake
psycopg connection, and a fake embedding client returning deterministic
vectors. No real Supabase/Qdrant/embedding credentials are needed.

To confirm no regression in the existing modules:

```bash
pytest core/embedding/tests core/retrieval -v
python -m unittest core.api.tests.test_api
```

## Deploy on Ubuntu server (4GB RAM / 2 cores / 60GB disk)

1. Clone the repo, create `pass.env` with production values (chmod 600).
2. `pip install -r core/vector_store/requirements.txt`
3. Set `VS_ENV=production`. The settings validator refuses to start if
   `QDRANT_URL`, `QDRANT_API_KEY`, `ADMIN_API_TOKEN`, or `EMBEDDING_API_KEY`
   are missing.
4. Run under `systemd` as part of the `core/api` ASGI process (uvicorn/gunicorn
   + nginx in front, HTTPS only, restrict `/api/admin/*` to an internal
   network / VPN / IP allowlist).
5. First boot: trigger a **full sync** from the admin dashboard, then a
   **rebuild-sparse** (explicit confirm) to fix the initial `avgdl`.
6. Schedule a periodic incremental sync (cron or systemd timer) and a daily
   reconcile.

### Restart / recovery

* Sync state is persisted atomically to `.vs_state/sync_state.json`. After a
  crash or restart, the next incremental sync resumes from the last
  checkpoint; failed docs stay in the retry queue.
* No transaction spans Postgres and Qdrant (impossible without a distributed
  transaction coordinator). The system is **at-least-once** with idempotent
  upserts (stable UUID5 point ids) plus periodic reconciliation.

### View logs

```bash
tail -f logs/vector_store/vector_store.log   # JSON lines, scrubbed
```

### Change embedding model / reindex

1. Bump `EMBEDDING_API_DIMENSION` / `EMBEDDING_API_MODEL` in `core/embedding/config.yaml`.
2. Create a **new** collection (e.g. `jobs_v2`) via `QDRANT_COLLECTION=jobs_v2`.
3. Run a full sync + rebuild-sparse.
4. Cut over retrieval by flipping `QDRANT_COLLECTION` once the new collection
   is verified. Never mix vectors from different models in one collection.

## Limitations and assumptions

* **Source of truth is the Supabase 4-table schema** (`job_ads` + `companies`
  + `skills` + `job_skills`). The central_database_pipeline 2-table layout is
  NOT supported by this module's repository; a schema mismatch is reported, not
  silently worked around.
* **No `deleted_at`**: physical deletes are caught only by reconciliation.
* **`is_expired` is the only liveness flag**; there is no `status` / `is_active`.
* **`avgdl` drift**: incremental syncs use the last persisted `avgdl`. Run
  `rebuild-sparse` after large bulk changes for fully consistent sparse weights.
* **At-least-once delivery**: idempotent upserts (stable UUID5) + reconciliation
  guarantee eventual consistency, not exactly-once.
* **Single-server**: state is a local JSON file. For multi-server deployments,
  move `SyncStateStore` onto Postgres or Redis (the interface is small).
* **No real integration tests run yet**: per the project decision, all tests
  use mocks and in-memory Qdrant. Production validation against real Supabase
  and a real Qdrant server is a deployment-time checklist item.
