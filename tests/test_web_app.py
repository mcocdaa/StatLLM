import asyncio
import os
import tempfile
import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from starlette.requests import Request
import uvicorn.importer

from statllm.archive import export_archive_bundle
from statllm.database import Database
from statllm.seed_data import seed_database
from web.app import (
    MAX_ARCHIVE_UPLOAD_BYTES,
    ContributeRequest,
    EvaluateRequest,
    SingleProbeTestRequest,
    SubmissionItem,
    create_app,
)


def _find_route_endpoint(app, path: str, method: str = None):
    for route in app.routes:
        if getattr(route, "path", None) == path:
            if method is None or method.upper() in getattr(route, "methods", set()):
                return route.endpoint
    raise AssertionError(f"Route {method or '*'} {path} not found")


def _make_mock_request(body: bytes, headers: dict = None) -> Request:
    raw_headers = []
    for k, v in (headers or {}).items():
        raw_headers.append((k.lower().encode("latin-1"), str(v).encode("latin-1")))
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/archive/import",
        "headers": raw_headers,
    }
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.request", "body": b"", "more_body": False}

    return Request(scope, receive)


@pytest.fixture
def test_app_and_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    db = Database(path)
    seed_database(db, samples_per_probe=20)
    app = create_app(path)
    yield app, db
    if os.path.exists(path):
        os.remove(path)


@pytest.fixture
def test_app_with_admin_token():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    db = Database(path)
    seed_database(db, samples_per_probe=15)
    token = "super-secret-statllm-admin-token-2026"
    app = create_app(path, admin_token=token)
    yield app, db, token
    if os.path.exists(path):
        os.remove(path)


def test_evaluate_without_claimed_model_does_not_poison(test_app_and_db):
    app, db = test_app_and_db
    stats_before = db.get_stats()
    initial_user_samples = stats_before["user_samples"]

    eval_func = _find_route_endpoint(app, "/api/evaluate", "POST")

    req = EvaluateRequest(
        submissions=[SubmissionItem(probe_id="arr_int5", raw_text="[1, 2, 3, 4, 5]")],
        consent_to_collect=True,
        claimed_model=None,
    )
    result = eval_func(req)

    assert result["saved_samples_count"] == 0
    assert result["claimed_model"] is None

    stats_after = db.get_stats()
    assert stats_after["user_samples"] == initial_user_samples


def test_evaluate_with_explicit_claimed_model_saves_and_registers(test_app_and_db):
    app, db = test_app_and_db
    stats_before = db.get_stats()
    initial_user_samples = stats_before["user_samples"]

    eval_func = _find_route_endpoint(app, "/api/evaluate", "POST")

    req = EvaluateRequest(
        submissions=[SubmissionItem(probe_id="arr_int5", raw_text="[14, 28, 55, 72, 91]")],
        consent_to_collect=True,
        claimed_model="New-Community-Model-7B",
    )
    result = eval_func(req)

    assert result["saved_samples_count"] == 1
    assert result["claimed_model"] == "New-Community-Model-7B"

    stats_after = db.get_stats()
    assert stats_after["user_samples"] == initial_user_samples + 1
    models = [m["name"] for m in db.list_models()]
    assert "New-Community-Model-7B" in models


def test_evaluate_consent_skips_duplicate_rows_and_refreshes_cluster(test_app_and_db):
    app, db = test_app_and_db
    stats_before = db.get_stats()
    initial_user_samples = stats_before["user_samples"]

    eval_func = _find_route_endpoint(app, "/api/evaluate", "POST")

    req = EvaluateRequest(
        submissions=[
            SubmissionItem(probe_id="arr_int5", raw_text="[14, 28, 55, 72, 91]"),
            SubmissionItem(probe_id="arr_int5", raw_text="[14, 28, 55, 72, 91]"),  # duplicate
            SubmissionItem(probe_id="arr_int5", raw_text="[7, 19, 33, 64, 88]"),   # unique
        ],
        consent_to_collect=True,
        claimed_model="Dup-Filter-Model-1B",
    )
    result = eval_func(req)

    # Duplicate row must be skipped: only 2 unique valid samples saved
    assert result["evaluation"]["has_duplicate_submissions"] is True
    assert result["saved_samples_count"] == 2
    assert result["claimed_model"] == "Dup-Filter-Model-1B"

    stats_after = db.get_stats()
    assert stats_after["user_samples"] == initial_user_samples + 2

    # cluster_data returned by /api/evaluate must include the newly fitted model with count 2
    clusters_by_name = {c["model_name"]: c for c in result["cluster_data"]["clusters"]}
    assert "Dup-Filter-Model-1B" in clusters_by_name
    assert clusters_by_name["Dup-Filter-Model-1B"]["sample_count"] == 2


def test_contribute_endpoint_and_pca_fit_ordering(test_app_and_db):
    app, db = test_app_and_db

    contrib_func = _find_route_endpoint(app, "/api/contribute", "POST")
    cluster_func = _find_route_endpoint(app, "/api/cluster", "GET")

    req = ContributeRequest(
        model_name="Custom-FineTuned-Model",
        probe_id="arr_int5",
        raw_text="[19, 31, 47, 62, 85]",
        weight=0.2,
    )
    result = contrib_func(req)

    assert result["status"] == "success"
    models = [m["name"] for m in db.list_models()]
    assert "Custom-FineTuned-Model" in models

    # Sample must be added BEFORE fitting PCA so the model has non-zero samples in cluster payload
    cluster_data = cluster_func()
    clusters_by_name = {c["model_name"]: c for c in cluster_data["clusters"]}
    assert "Custom-FineTuned-Model" in clusters_by_name
    assert clusters_by_name["Custom-FineTuned-Model"]["sample_count"] >= 1


def test_contribute_rejects_invalid_weights_and_xss_model_names():
    # weight > 0.5 rejected
    with pytest.raises(ValidationError):
        ContributeRequest(
            model_name="Safe-Model",
            probe_id="arr_int5",
            raw_text="[1, 2, 3, 4, 5]",
            weight=0.51,
        )

    with pytest.raises(ValidationError):
        ContributeRequest(
            model_name="Safe-Model",
            probe_id="arr_int5",
            raw_text="[1, 2, 3, 4, 5]",
            weight=1e6,
        )

    # weight <= 0 rejected
    for bad_w in (0.0, -0.2, -100.0):
        with pytest.raises(ValidationError):
            ContributeRequest(
                model_name="Safe-Model",
                probe_id="arr_int5",
                raw_text="[1, 2, 3, 4, 5]",
                weight=bad_w,
            )

    # XSS / HTML / SQL-like characters in model_name rejected
    for bad_name in (
        "<script>alert(1)</script>",
        'Model" onclick="alert(1)',
        "Model' OR '1'='1",
        "Model;DROP TABLE samples",
        "A" * 65,
    ):
        with pytest.raises(ValidationError):
            ContributeRequest(
                model_name=bad_name,
                probe_id="arr_int5",
                raw_text="[1, 2, 3, 4, 5]",
                weight=0.2,
            )

    # Same strict validation on EvaluateRequest
    with pytest.raises(ValidationError):
        EvaluateRequest(
            submissions=[SubmissionItem(probe_id="arr_int5", raw_text="[1, 2, 3, 4, 5]")],
            consent_to_collect=True,
            claimed_model="<img src=x onerror=alert(1)>",
        )

    with pytest.raises(ValidationError):
        EvaluateRequest(
            submissions=[SubmissionItem(probe_id="arr_int5", raw_text="[1, 2, 3, 4, 5]")] * 101
        )

    with pytest.raises(ValidationError):
        SubmissionItem(probe_id="arr_int5", raw_text="x" * 8001)


def test_single_probe_returns_fitness_and_handles_invalid_input(test_app_and_db):
    app, db = test_app_and_db
    single_func = _find_route_endpoint(app, "/api/evaluate/single-probe", "POST")

    # Default positional_lambda aligned to 0.5
    req_default = SingleProbeTestRequest(probe_id="arr_int5", raw_text="[17, 64, 92, 8, 41]")
    assert req_default.positional_lambda == 0.5

    models = [m["name"] for m in db.list_models()]
    req_valid = SingleProbeTestRequest(
        probe_id="arr_int5",
        raw_text="[17, 64, 92, 8, 41]",
        model_A=models[0],
        model_B=models[1],
    )
    res_valid = single_func(req_valid)
    assert res_valid["is_valid"] is True
    assert isinstance(res_valid["fitness"], dict)
    assert len(res_valid["fitness"]) == len(models)
    for m_name, fit_val in res_valid["fitness"].items():
        assert 0.0 <= fit_val <= 1.0

    # Invalid input cleanly returns is_valid=False
    req_invalid = SingleProbeTestRequest(
        probe_id="arr_int5",
        raw_text="not a valid array at all",
        model_A=models[0],
        model_B=models[1],
    )
    res_invalid = single_func(req_invalid)
    assert res_invalid["is_valid"] is False


def test_archive_import_disabled_without_configured_token(test_app_and_db, monkeypatch):
    monkeypatch.delenv("STATLLM_ADMIN_TOKEN", raising=False)
    app, db = test_app_and_db
    import_func = _find_route_endpoint(app, "/api/archive/import", "POST")

    zip_bytes = export_archive_bundle(db)
    req = _make_mock_request(zip_bytes, headers={"X-Admin-Token": "any-token"})
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(import_func(req, mode="merge"))
    assert exc_info.value.status_code == 403
    assert "STATLLM_ADMIN_TOKEN" in exc_info.value.detail


def test_archive_import_auth_and_size_limits(test_app_with_admin_token):
    app, db, token = test_app_with_admin_token
    import_func = _find_route_endpoint(app, "/api/archive/import", "POST")

    zip_bytes = export_archive_bundle(db)

    # Missing token -> 403
    req_missing = _make_mock_request(zip_bytes)
    with pytest.raises(HTTPException) as exc_missing:
        asyncio.run(import_func(req_missing, mode="merge"))
    assert exc_missing.value.status_code == 403

    # Wrong token -> 403
    req_wrong = _make_mock_request(zip_bytes, headers={"X-Admin-Token": "wrong-token"})
    with pytest.raises(HTTPException) as exc_wrong:
        asyncio.run(import_func(req_wrong, mode="merge"))
    assert exc_wrong.value.status_code == 403

    # Valid X-Admin-Token -> succeeds
    req_ok_hdr = _make_mock_request(zip_bytes, headers={"X-Admin-Token": token})
    res_ok_hdr = asyncio.run(import_func(req_ok_hdr, mode="merge"))
    assert res_ok_hdr["status"] == "success"

    # Valid Authorization: Bearer <token> -> succeeds
    req_ok_bearer = _make_mock_request(zip_bytes, headers={"Authorization": f"Bearer {token}"})
    res_ok_bearer = asyncio.run(import_func(req_ok_bearer, mode="merge"))
    assert res_ok_bearer["status"] == "success"

    # Oversized Content-Length header (> 50MB) -> 413
    req_too_large_hdr = _make_mock_request(
        b"small",
        headers={
            "X-Admin-Token": token,
            "Content-Length": str(MAX_ARCHIVE_UPLOAD_BYTES + 1),
        },
    )
    with pytest.raises(HTTPException) as exc_413_hdr:
        asyncio.run(import_func(req_too_large_hdr, mode="merge"))
    assert exc_413_hdr.value.status_code == 413

    # Oversized actual body (> 50MB without Content-Length header) -> 413
    oversized_body = b"0" * (MAX_ARCHIVE_UPLOAD_BYTES + 1)
    req_too_large_body = _make_mock_request(
        oversized_body,
        headers={"X-Admin-Token": token},
    )
    with pytest.raises(HTTPException) as exc_413_body:
        asyncio.run(import_func(req_too_large_body, mode="merge"))
    assert exc_413_body.value.status_code == 413


def test_lazy_init_lifespan_and_uvicorn_entrypoint(test_app_and_db, tmp_path, monkeypatch):
    import web.app as web_app_module

    app, _db = test_app_and_db

    # create_app must NOT eagerly fit PCA at construction time (deferred to lifespan or lazy route access)
    assert app.state.cluster_projector.is_fitted is False

    # Lazy access via /api/cluster fits on demand
    cluster_func = _find_route_endpoint(app, "/api/cluster", "GET")
    data = cluster_func()
    assert app.state.cluster_projector.is_fitted is True
    assert len(data["clusters"]) >= 2

    # Lifespan runs cleanly
    async def _run_lifespan():
        async with app.router.lifespan_context(app):
            assert app.state.cluster_projector.is_fitted is True

    asyncio.run(_run_lifespan())

    # uvicorn web.app:app entrypoint resolves cleanly inside an isolated tmp dir (never touching repo statllm.db)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(web_app_module, "_default_app", None)
    resolved = uvicorn.importer.import_from_string("web.app:app")
    assert getattr(resolved, "title", None) == "StatLLM API"
    assert resolved.state.cluster_projector.is_fitted is False
    monkeypatch.setattr(web_app_module, "_default_app", None)
