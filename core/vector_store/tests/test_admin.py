"""Admin API tests: auth, endpoints, live dashboard, disabled-when-no-token."""
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.vector_store import admin
from core.vector_store.qdrant_repo import ensure_collection

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.vector_store import admin


@pytest.fixture
def app(settings, manager):
    admin.reset_manager()
    # Inject our configured settings + manager.
    import core.vector_store.admin as adm
    adm._settings = settings
    adm._manager = manager
    app = FastAPI()
    app.include_router(admin.router)
    return app


@pytest.fixture
def client(app):
    return TestClient(app)


def test_health_requires_token(client):
    r = client.get("/api/admin/health")
    assert r.status_code == 401 or r.status_code == 404


def test_health_with_token(client, settings):
    r = client.get("/api/admin/health", headers={"Authorization": f"Bearer {settings.admin_api_token}"})
    assert r.status_code == 200
    data = r.json()
    assert "postgres" in data
    assert "qdrant" in data


def test_status(client, settings):
    r = client.get("/api/admin/status", headers={"Authorization": f"Bearer {settings.admin_api_token}"})
    assert r.status_code == 200
    assert "collection" in r.json()


def test_collection_endpoint(client, settings):
    r = client.get("/api/admin/collection", headers={"Authorization": f"Bearer {settings.admin_api_token}"})
    assert r.status_code == 200


def test_sync_preview(client, settings):
    r = client.post("/api/admin/sync/preview",
                    json={"mode": "incremental"},
                    headers={"Authorization": f"Bearer {settings.admin_api_token}"})
    assert r.status_code == 200
    assert "total_in_source" in r.json()


def test_start_sync_returns_job_id(client, settings):
    from core.vector_store.qdrant_repo import ensure_collection
    ensure_collection(admin.get_manager()._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    r = client.post("/api/admin/sync",
                    json={"mode": "full"},
                    headers={"Authorization": f"Bearer {settings.admin_api_token}"})
    assert r.status_code == 202
    body = r.json()
    assert "job_id" in body
    # Wait briefly for completion.
    import time
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        detail = client.get(f"/api/admin/sync/{body['job_id']}",
                            headers={"Authorization": f"Bearer {settings.admin_api_token}"})
        if detail.json().get("status") != "running":
            break
        time.sleep(0.05)
    assert detail.status_code == 200


def test_sync_history(client, settings):
    r = client.get("/api/admin/sync/history",
                   headers={"Authorization": f"Bearer {settings.admin_api_token}"})
    assert r.status_code == 200
    assert "jobs" in r.json()


def test_reconcile(client, settings):
    from core.vector_store.qdrant_repo import ensure_collection
    ensure_collection(admin.get_manager()._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    admin.get_manager().sync.__wrapped__ if False else None
    # Run a sync first so the collection has data.
    admin.get_manager().sync()
    r = client.post("/api/admin/reconcile",
                    headers={"Authorization": f"Bearer {settings.admin_api_token}"})
    assert r.status_code == 200
    assert "postgres_count" in r.json()


def test_rebuild_sparse_requires_confirm(client, settings):
    from core.vector_store.qdrant_repo import ensure_collection
    ensure_collection(admin.get_manager()._qdrant.client, settings.qdrant_collection,
                      dimension=settings.embedding_dimension, on_disk=True)
    admin.get_manager().sync()
    r = client.post("/api/admin/rebuild-sparse",
                    json={"confirm": False},
                    headers={"Authorization": f"Bearer {settings.admin_api_token}"})
    assert r.status_code == 200
    assert r.json()["ok"] is False


def test_logs_endpoint(client, settings):
    r = client.get("/api/admin/logs",
                   headers={"Authorization": f"Bearer {settings.admin_api_token}"})
    assert r.status_code == 200
    assert "logs" in r.json()


def test_dashboard(client, settings):
    r = client.get("/api/admin/dashboard",
                   headers={"Authorization": f"Bearer {settings.admin_api_token}"})
    assert r.status_code == 200
    assert "Fanoos" in r.text


def test_admin_disabled_when_no_token(settings, manager):
    """When ADMIN_API_TOKEN is unset, every endpoint returns 404."""
    admin.reset_manager()
    settings_no_token = settings.__class__(
        env="testing", database_url="postgresql://fake",
        qdrant_collection="jobs_test", embedding_dimension=8,
        state_dir=settings.state_dir, log_dir=settings.log_dir,
        admin_api_token=None,
    )
    import core.vector_store.admin as adm
    adm._settings = settings_no_token
    adm._manager = manager
    app = FastAPI()
    app.include_router(admin.router)
    c = TestClient(app)
    r = c.get("/api/admin/health")
    assert r.status_code == 404
