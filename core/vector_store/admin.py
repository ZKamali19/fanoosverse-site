"""Admin API router for the vector_store module.

Mounted by ``core/api/main.py`` under ``/api/admin``. Every endpoint requires a
bearer token (``ADMIN_API_TOKEN``). If the token is unset, the router still
mounts but every endpoint returns ``404`` so the admin surface is effectively
disabled — there is no unauthenticated path to the manager.

Long operations (sync, reconcile, retry, rebuild) start a background job and
return the ``job_id`` immediately; the client polls ``GET /api/admin/sync/{job_id}``.
"""

from __future__ import annotations

import os
import logging
import threading
import time
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from .contracts import SyncJob, SyncMode
from .embedding_adapter import EmbeddingAdapter, PointBuilder

from .manager import VectorStoreManager

from .postgres_repo import PostgresRepository
from .qdrant_repo import QdrantRepository
from .settings import VectorStoreSettings, load_settings
from .sync_state import SyncStateStore

router = APIRouter(prefix="/api/admin", tags=["fanoos-admin"])

# Module-level singletons. Built lazily by ``get_manager`` so importing the
# router has no side effects (important: core/api must stay importable without
# a configured environment).
_manager_lock = threading.Lock()
_manager: VectorStoreManager | None = None
_settings: VectorStoreSettings | None = None


# ---------------------------------------------------------------------------
# Logging setup (folded from logging_setup.py). JSON structured logs to a
# rotating file + stderr. Scrubs DSNs / API keys / passwords.
# ---------------------------------------------------------------------------
_SCRUB_PATTERNS = [
    __import__("re").compile(r"(postgresql://[^:]+:)([^@]+)(@)"),
    __import__("re").compile(r"(password=)([^\s]+)", __import__("re").IGNORECASE),
    __import__("re").compile(r"(Bearer\s+)([^\s]+)"),
    __import__("re").compile(r"(api[_-]?key=)([^\s,]+)", __import__("re").IGNORECASE),
]
import json as _json
import logging.handlers as _handlers


def _scrub(value: str) -> str:
    for pat in _SCRUB_PATTERNS:
        value = pat.sub(r"\1***\3" if pat.groups == 3 else r"\1***", value)
    return value


class _ScrubbingFilter(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        scrubbed = _scrub(msg)
        if scrubbed != msg:
            record.msg = scrubbed
            record.args = ()
        return True


class _JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "module": record.name,
            "msg": _scrub(record.getMessage()),
        }
        if hasattr(record, "job_id"):
            payload["job_id"] = record.job_id
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return _json.dumps(payload, ensure_ascii=False)


def configure_logging(settings):
    import logging as _logging
    logger = _logging.getLogger("core.vector_store")
    logger.setLevel(getattr(_logging, settings.log_level.upper(), _logging.INFO))
    logger.handlers.clear()
    log_dir = __import__("pathlib").Path(settings.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    file_path = log_dir / "vector_store.log"
    fh = _handlers.RotatingFileHandler(file_path, maxBytes=10 * 1024 * 1024,
                                       backupCount=5, encoding="utf-8")
    fh.setFormatter(_JsonFormatter())
    fh.addFilter(_ScrubbingFilter())
    logger.addHandler(fh)
    sh = _logging.StreamHandler()
    sh.setFormatter(_JsonFormatter())
    sh.addFilter(_ScrubbingFilter())
    logger.addHandler(sh)
    return logger


def get_recent_logs(settings, limit=50):
    import json as _json2
    path = __import__("pathlib").Path(settings.log_dir) / "vector_store.log"
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out = []
    for line in lines[-limit:]:
        try:
            out.append(_json2.loads(line))
        except _json2.JSONDecodeError:
            out.append({"msg": line})
    return out


def require_admin(request: Request) -> str:
    """FastAPI dependency: enforce the bearer ADMIN_API_TOKEN.

    Returns the presented token string on success. Returns 404 when admin is
    disabled (no token configured), 401 on missing/invalid token.
    """
    s = _ensure_settings()
    token = s.admin_api_token
    if not token:
        raise HTTPException(status_code=404, detail="admin disabled")
    header = request.headers.get("authorization") or request.headers.get("Authorization")
    if not header or not header.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    presented = header.split(" ", 1)[1].strip()
    if presented != token:
        raise HTTPException(status_code=401, detail="invalid token")
    return presented


def _ensure_settings() -> VectorStoreSettings:
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings


def get_manager() -> VectorStoreManager:
    """Build (once) and return the global VectorStoreManager."""
    global _manager
    if _manager is not None:
        return _manager
    with _manager_lock:
        if _manager is None:
            s = _ensure_settings()
            configure_logging(s)
            pg = PostgresRepository(s)
            qd = QdrantRepository(s)
            embed = EmbeddingAdapter(s)
            pb = PointBuilder()
            state = SyncStateStore(s.state_dir)
            _manager = VectorStoreManager(
                s, pg_repo=pg, qdrant_repo=qd, embedding_adapter=embed,
                point_builder=pb, state_store=state,
            )
    return _manager


def reset_manager() -> None:
    """Reset module singletons. For tests."""
    global _manager, _settings
    with _manager_lock:
        _manager = None
        _settings = None


# ----- request/response models -----
class SyncRequest(BaseModel):
    mode: SyncMode = Field(SyncMode.INCREMENTAL)


class PreviewRequest(BaseModel):
    mode: SyncMode = Field(SyncMode.INCREMENTAL)
    since: datetime | None = None


class RebuildRequest(BaseModel):
    confirm: bool = False


# ----- rate limiter (simple in-memory, per token) -----
_call_times: dict[str, list[float]] = {}


def _rate_limit(token: str, per_minute: int) -> None:
    if per_minute <= 0:
        return
    now = time.monotonic()
    bucket = _call_times.setdefault(token, [])
    bucket[:] = [t for t in bucket if now - t < 60.0]
    if len(bucket) >= per_minute:
        raise HTTPException(status_code=429, detail="rate limit exceeded")
    bucket.append(now)


# ----- endpoints -----
@router.get("/health")
def health(_: str = Depends(require_admin)) -> JSONResponse:
    return JSONResponse(get_manager().health())


@router.get("/status")
def status_endpoint(_: str = Depends(require_admin)) -> JSONResponse:
    return JSONResponse(get_manager().status())


@router.get("/collection")
def collection_endpoint(_: str = Depends(require_admin)) -> JSONResponse:
    return JSONResponse(get_manager().verify_collection())


@router.get("/sync/history")
def sync_history(_: str = Depends(require_admin)) -> JSONResponse:
    return JSONResponse({"jobs": get_manager()._state.list_jobs(limit=20)})


@router.get("/sync/{job_id}")
def sync_detail(job_id: str, _: str = Depends(require_admin)) -> JSONResponse:
    job = get_manager()._state.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return JSONResponse(job.to_dict())


@router.post("/sync/preview")
def sync_preview(req: PreviewRequest, token: str = Depends(require_admin)) -> JSONResponse:
    s = _ensure_settings()
    _rate_limit(token, s.admin_rate_limit_per_minute)
    preview = get_manager().preview(req.mode, req.since)
    return JSONResponse(preview.to_dict())


@router.post("/sync")
def start_sync(req: SyncRequest, token: str = Depends(require_admin)) -> JSONResponse:
    s = _ensure_settings()
    _rate_limit(token, s.admin_rate_limit_per_minute)
    try:
        job = get_manager().sync_async(req.mode)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return JSONResponse({"job_id": job.job_id, "status": job.status.value,
                         "started_at": job.started_at}, status_code=202)


@router.post("/sync/retry")
def retry_failed(token: str = Depends(require_admin)) -> JSONResponse:
    s = _ensure_settings()
    _rate_limit(token, s.admin_rate_limit_per_minute)
    try:
        job = get_manager().retry_failed()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return JSONResponse(job.to_dict())


@router.post("/reconcile")
def reconcile(token: str = Depends(require_admin)) -> JSONResponse:
    s = _ensure_settings()
    _rate_limit(token, s.admin_rate_limit_per_minute)
    try:
        result = get_manager().reconcile()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return JSONResponse(result)


@router.post("/rebuild-sparse")
def rebuild_sparse(req: RebuildRequest, token: str = Depends(require_admin)) -> JSONResponse:
    s = _ensure_settings()
    _rate_limit(token, s.admin_rate_limit_per_minute)
    try:
        result = get_manager().rebuild_sparse(confirm=req.confirm)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return JSONResponse(result)


@router.get("/logs")
def logs(_: str = Depends(require_admin)) -> JSONResponse:
    s = _ensure_settings()
    return JSONResponse({"logs": get_recent_logs(s, limit=50)})


@router.get("/process-metrics")
def process_metrics(_: str = Depends(require_admin)) -> JSONResponse:
    """CPU / RAM / disk usage of the current process and the log disk."""
    try:
        import psutil
    except ImportError:
        return JSONResponse({"ok": False, "error": "psutil not installed"})
    proc = psutil.Process()
    mem = proc.memory_info()
    disk = psutil.disk_usage(_ensure_settings().state_dir)
    return JSONResponse({
        "ok": True,
        "rss_mb": round(mem.rss / 1024 / 1024, 1),
        "cpu_percent": proc.cpu_percent(interval=0.1),
        "create_time": datetime.utcfromtimestamp(proc.create_time()).isoformat(),
        "disk_total_gb": round(disk.total / 1024 ** 3, 1),
        "disk_used_gb": round(disk.used / 1024 ** 3, 1),
        "disk_free_gb": round(disk.free / 1024 ** 3, 1),
    })


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard(_: str = Depends(require_admin)) -> HTMLResponse:
    """Live admin dashboard: auto-polling counts, action buttons, jobs + logs.

    Vanilla JS (no framework). Token is entered once and stored in
    sessionStorage; every request uses it as a Bearer header. Polls
    /api/admin/status every 5s and updates counts in real time.
    """
    return HTMLResponse(_DASHBOARD_HTML)


_DASHBOARD_HTML = r"""<!doctype html>
<html lang="en" dir="ltr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fanoos Vector Store — Admin</title>
<style>
  *{box-sizing:border-box} body{font-family:Inter,system-ui,sans-serif;margin:0;background:#0f172a;color:#e2e8f0}
  header{background:#1e293b;padding:1rem 2rem;border-bottom:2px solid #38bdf8}
  header h1{margin:0;color:#38bdf8;font-size:1.3rem}
  .wrap{max-width:1100px;margin:0 auto;padding:1.5rem}
  .row{display:flex;gap:1rem;flex-wrap:wrap}
  .card{background:#1e293b;padding:1rem 1.2rem;border-radius:.6rem;flex:1;min-width:200px}
  .card h3{margin:0 0 .6rem;font-size:.9rem;color:#94a3b8;text-transform:uppercase;letter-spacing:.03em}
  .num{font-size:2rem;font-weight:700;color:#22c55e}
  .num.warn{color:#f59e0b}.num.err{color:#ef4444}.num.muted{color:#64748b}
  .badge{display:inline-block;padding:.15rem .5rem;border-radius:.3rem;font-size:.75rem}
  .badge.ok{background:#14532d;color:#86efac}.badge.bad{background:#7f1d1d;color:#fca5a5}
  .badge.warn{background:#78350f;color:#fcd34d}
  button{background:#38bdf8;color:#0f172a;border:none;padding:.5rem .9rem;border-radius:.4rem;
         font-family:inherit;font-weight:600;cursor:pointer;margin:.2rem}
  button:hover{background:#0ea5e9} button:disabled{opacity:.4;cursor:wait}
  button.danger{background:#ef4444;color:#fff} button.danger:hover{background:#dc2626}
  table{width:100%;border-collapse:collapse;font-size:.8rem;margin-top:.5rem}
  th,td{text-align:left;padding:.4rem .5rem;border-bottom:1px solid #334155}
  th{color:#94a3b8;font-weight:600} td.mono{font-family:monospace;color:#cbd5e1}
  #logs{max-height:240px;overflow:auto;background:#0f172a;border:1px solid #334155;
        border-radius:.4rem;padding:.5rem;font-family:monospace;font-size:.72rem}
  .logline{margin:0 0 .2rem} .lvl-ERROR{color:#fca5a5}
  .lvl-WARNING{color:#fcd34d} .lvl-INFO{color:#94a3b8}
  #tokenrow{margin-bottom:1rem} input{background:#0f172a;color:#e2e8f0;border:1px solid #334155;
        padding:.4rem;border-radius:.3rem;font-family:inherit}
  .toast{position:fixed;bottom:1rem;left:1rem;background:#22c55e;color:#0f172a;
        padding:.6rem 1rem;border-radius:.4rem;font-weight:600;opacity:0;transition:opacity .3s}
  .toast.show{opacity:1}.toast.err{background:#ef4444;color:#fff}
</style></head><body>
<header><h1>Fanoos Vector Store — Admin</h1></header>
<div class="wrap">

<div id="tokenrow" class="card">
  <h3>Admin token (enter once — stored in sessionStorage)</h3>
  <input id="token" type="password" placeholder="ADMIN_API_TOKEN" style="width:60%">
  <button onclick="saveToken()">Save</button>
  <span id="tokstat" class="badge warn">token not set</span>
</div>

<div class="row">
  <div class="card"><h3>PostgreSQL records</h3><div id="pg_count" class="num muted">—</div></div>
  <div class="card"><h3>Qdrant points</h3><div id="qd_count" class="num muted">—</div></div>
  <div class="card"><h3>Last successful sync</h3><div id="last_ok" class="num muted" style="font-size:1rem">—</div></div>
  <div class="card"><h3>Failed records</h3><div id="failed" class="num muted">—</div></div>
</div>

<div class="row">
  <div class="card"><h3>Connection status</h3>
    Postgres: <span id="h_pg" class="badge warn">…</span><br>
    Qdrant: <span id="h_qd" class="badge warn">…</span><br>
    Embedding: <span id="h_em" class="badge warn">…</span>
  </div>
  <div class="card"><h3>Current job</h3><div id="cur_job" class="num muted" style="font-size:1rem">—</div></div>
  <div class="card"><h3>Checkpoint</h3><div id="ckpt" class="num muted" style="font-size:.85rem">—</div></div>
  <div class="card"><h3>Collection</h3><div id="coll" class="num muted" style="font-size:1rem">—</div></div>
</div>

<div class="card">
  <h3>Operations</h3>
  <button onclick="act('sync/preview','POST',null,'Preview done')">Preview</button>
  <button onclick="act('sync','POST',{mode:'incremental'})">Sync incremental</button>
  <button onclick="act('sync','POST',{mode:'full'})" class="danger">Sync full</button>
  <button onclick="act('sync/retry','POST',null)">Retry failed</button>
  <button onclick="act('reconcile','POST',null)">Reconcile</button>
  <button onclick="act('rebuild-sparse','POST',{confirm:true})" class="danger">Rebuild sparse</button>
  <button onclick="refresh()">Refresh</button>
</div>

<div class="card">
  <h3>Recent jobs (last 20)</h3>
  <table><thead><tr><th>ID</th><th>Mode</th><th>Status</th><th>Started</th><th>Total</th><th>OK</th><th>Failed</th></tr></thead>
  <tbody id="jobs"><tr><td colspan="7" class="muted">…</td></tr></tbody></table>
</div>

<div class="card">
  <h3>Recent logs</h3>
  <div id="logs"><div class="logline">…</div></div>
</div>

</div>
<div id="toast" class="toast"></div>

<script>
const B='/api/admin/';
function tok(){return sessionStorage.getItem('vs_token')||''}
function saveToken(){sessionStorage.setItem('vs_token',document.getElementById('token').value);
  document.getElementById('tokstat').textContent='saved';
  document.getElementById('tokstat').className='badge ok';refresh()}
function headers(){return {'Authorization':'Bearer '+tok(),'Content-Type':'application/json'}}
function toast(msg,err){const t=document.getElementById('toast');t.textContent=msg;
  t.className='toast show'+(err?' err':'');setTimeout(()=>t.className='toast',2500)}
async function api(path,method,body){
  if(!tok()){toast('Enter token first',true);return null}
  try{const r=await fetch(B+path,{method,headers:headers(),body:body?JSON.stringify(body):null});
    if(!r.ok){const e=await r.text();toast('Error: '+r.status+' '+e.slice(0,80),true);return null}
    return await r.json()}catch(e){toast('Network error: '+e,true);return null}}
function badge(ok){return '<span class="badge '+(ok?'ok':'bad')+'">'+(ok?'up':'down')+'</span>'}
async function refresh(){
  const st=await api('status','GET');if(!st)return;
  const el=id=>document.getElementById(id);
  el('pg_count').textContent=(st.job_ads_in_postgres!==null&&st.job_ads_in_postgres!==undefined)?st.job_ads_in_postgres:'—';
  el('qd_count').textContent=(st.points_in_qdrant!==null&&st.points_in_qdrant!==undefined)?st.points_in_qdrant:'—';
  el('last_ok').textContent=st.last_success_at||'never';
  el('failed').textContent=st.failed_docs_count||0;
  el('failed').className='num'+(st.failed_docs_count>0?' err':'');
  el('cur_job').textContent=st.current_job_id||'—';
  el('ckpt').textContent=st.last_checkpoint?st.last_checkpoint[1]:'—';
  el('coll').textContent=st.collection||'—';
  const h=await api('health','GET');if(h){
    el('h_pg').innerHTML=badge(h.postgres&&h.postgres.ok&&h.postgres.reachable);
    el('h_qd').innerHTML=badge(h.qdrant&&h.qdrant.ok&&h.qdrant.reachable);
    el('h_em').innerHTML=badge(h.embedding&&h.embedding.ok)}
  const j=await api('sync/history','GET');if(j&&j.jobs){
    el('jobs').innerHTML=j.jobs.map(x=>'<tr><td class="mono">'+(x.job_id||'').slice(0,12)+'</td><td>'+
      x.mode+'</td><td><span class="badge '+(x.status==='success'?'ok':x.status==='failed'?'bad':'warn')+'">'+
      x.status+'</span></td><td>'+(x.started_at||'').slice(0,19)+'</td><td>'+x.total+
      '</td><td>'+((x.new||0)+(x.re_embedded||0)+(x.payload_updated||0)+(x.unchanged||0))+'</td><td>'+
      x.failed+'</td></tr>').join('')}
  const l=await api('logs','GET');if(l&&l.logs){
    el('logs').innerHTML=l.logs.slice(-30).reverse().map(x=>
      '<div class="logline"><span class="lvl-'+x.level+'">['+x.level+']</span> '+(x.msg||'')+'</div>').join('')}}
async function act(path,method,body,label){
  const r=await api(path,method,body);if(r){
    toast(label||('done: '+path));
    if(path==='sync'){toast('Job started: '+(r.job_id||'').slice(0,12))}
    setTimeout(refresh,600)}}
if(tok()){document.getElementById('token').value=tok();
  document.getElementById('tokstat').textContent='saved';
  document.getElementById('tokstat').className='badge ok'}
refresh();setInterval(refresh,5000);
</script>
</body></html>
"""