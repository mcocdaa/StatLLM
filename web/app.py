"""
StatLLM Web API Application.
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hmac
import os
import re
import threading
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from statllm import __version__
from statllm.archive import export_archive_bundle, import_archive_bundle
from statllm.cluster import ClusterProjector
from statllm.database import Database
from statllm.engine import LikelihoodEvaluator
from statllm.matrix import (
    clear_matrix_cache,
    get_probe_matrix,
    rank_probes_by_discrimination,
    warm_up_matrix_cache,
)
from statllm.probes import get_probe, list_probes


MAX_ARCHIVE_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
MODEL_NAME_REGEX = re.compile(r"^[A-Za-z0-9 ._:/+-]+$")


def _validate_model_name_value(value: str, *, allow_empty: bool = False) -> Optional[str]:
    cleaned = value.strip()
    if not cleaned:
        if allow_empty:
            return None
        raise ValueError("Model name cannot be empty.")
    if len(cleaned) > 64:
        raise ValueError("Model name must be at most 64 characters.")
    if not MODEL_NAME_REGEX.fullmatch(cleaned):
        raise ValueError(
            "Model name contains disallowed characters. Allowed: letters, digits, spaces, and ._:/+-"
        )
    return cleaned


class SubmissionItem(BaseModel):
    probe_id: str = Field(..., min_length=1, max_length=64)
    raw_text: str = Field(..., max_length=8000)


class EvaluateRequest(BaseModel):
    submissions: List[SubmissionItem] = Field(..., min_length=1, max_length=100)
    consent_to_collect: bool = False
    claimed_model: Optional[str] = Field(None, max_length=64)
    positional_lambda: Optional[float] = Field(0.5, ge=0.0, le=1.0)

    @field_validator("claimed_model")
    @classmethod
    def validate_claimed_model(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return _validate_model_name_value(v, allow_empty=True)


class SingleProbeTestRequest(BaseModel):
    probe_id: str = Field(..., min_length=1, max_length=64)
    raw_text: str = Field(..., max_length=8000)
    model_A: Optional[str] = Field(None, max_length=64)
    model_B: Optional[str] = Field(None, max_length=64)
    positional_lambda: Optional[float] = Field(0.5, ge=0.0, le=1.0)


class ContributeRequest(BaseModel):
    model_name: str = Field(..., min_length=1, max_length=64)
    probe_id: str = Field(..., min_length=1, max_length=64)
    raw_text: str = Field(..., max_length=8000)
    weight: float = Field(0.2, gt=0.0, le=0.5)

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, v: str) -> str:
        validated = _validate_model_name_value(v, allow_empty=False)
        assert validated is not None
        return validated


def _extract_admin_token(request: Request) -> str:
    header_token = request.headers.get("x-admin-token")
    if header_token:
        return header_token.strip()
    auth_header = request.headers.get("authorization", "")
    if auth_header:
        parts = auth_header.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
    return ""


def create_app(db_path: str = "statllm.db", admin_token: Optional[str] = None) -> FastAPI:
    db = Database(db_path)
    evaluator = LikelihoodEvaluator(db, positional_lambda=0.5)
    cluster_projector = ClusterProjector(db)
    state_lock = threading.RLock()

    def _ensure_cluster_fitted() -> None:
        with state_lock:
            if not cluster_projector.is_fitted:
                cluster_projector.fit()

    def _startup_warmup() -> None:
        with state_lock:
            if not cluster_projector.is_fitted:
                cluster_projector.fit()
            warm_up_matrix_cache(db)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await asyncio.to_thread(_startup_warmup)
        yield

    app = FastAPI(
        title="StatLLM API",
        description="Statistical Large Language Model Fingerprinting & Attribution Engine",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.db = db
    app.state.evaluator = evaluator
    app.state.cluster_projector = cluster_projector
    app.state.state_lock = state_lock

    static_dir = os.path.join(os.path.dirname(__file__), "static")
    if os.path.exists(static_dir):
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/")
    def serve_index():
        index_path = os.path.join(static_dir, "index.html")
        if os.path.exists(index_path):
            return FileResponse(
                index_path,
                headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
            )
        return JSONResponse({"message": "StatLLM API is running. Static frontend not found."})

    @app.get("/api/probes")
    def get_probes():
        return list_probes()

    @app.get("/api/models")
    def get_models():
        with state_lock:
            return db.list_models()

    @app.get("/api/stats")
    def get_stats():
        with state_lock:
            return db.get_stats()

    @app.get("/api/token-usage")
    def get_token_usage():
        with state_lock:
            return db.get_token_usage_stats()

    @app.get("/api/cluster")
    def get_cluster():
        with state_lock:
            _ensure_cluster_fitted()
            return cluster_projector.get_cluster_data()

    @app.get("/api/probes/ranking")
    def get_probes_ranking_endpoint():
        try:
            with state_lock:
                return rank_probes_by_discrimination(db, evaluator)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/probes/{probe_id}/matrix")
    def get_probe_matrix_endpoint(probe_id: str, force_refresh: bool = False):
        try:
            with state_lock:
                return get_probe_matrix(db, evaluator, probe_id, force_refresh=force_refresh)
        except ValueError as ve:
            raise HTTPException(status_code=404, detail=str(ve))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/evaluate/single-probe")
    def evaluate_single_probe(req: SingleProbeTestRequest):
        probe = get_probe(req.probe_id)
        if not probe:
            raise HTTPException(status_code=400, detail=f"Unknown probe ID: {req.probe_id}")

        lam = req.positional_lambda if req.positional_lambda is not None else 0.5
        with state_lock:
            try:
                eval_res = evaluator.evaluate(
                    [{"probe_id": req.probe_id, "raw_text": req.raw_text}],
                    positional_lambda=lam,
                    n_boot=300,
                )
            except Exception as e:
                raise HTTPException(status_code=400, detail=str(e))

            parsed = eval_res["parsed_submissions"][0] if eval_res["parsed_submissions"] else {}
            posteriors = eval_res["posteriors"]

            pairwise_diagnostic = None
            if req.model_A and req.model_B:
                mA, mB = req.model_A.strip(), req.model_B.strip()
                pA = posteriors.get(mA, 0.0)
                pB = posteriors.get(mB, 0.0)
                delta = pA - pB

                # Look up baseline reference matrix
                try:
                    hist_matrix = get_probe_matrix(db, evaluator, req.probe_id)
                    pair_ref = hist_matrix.get("matrix", {}).get(mA, {}).get(mB, {})
                except Exception:
                    pair_ref = {}

                q_range = pair_ref.get("p05_p95_range", pair_ref.get("ci_95", []))
                pairwise_diagnostic = {
                    "model_A": mA,
                    "model_B": mB,
                    "pA": round(float(pA), 4),
                    "pB": round(float(pB), 4),
                    "instant_delta": round(float(delta), 4),
                    "historical_mean_delta": pair_ref.get("mean_margin"),
                    "historical_median_delta": pair_ref.get("median_margin"),
                    "historical_quantiles": pair_ref.get("quantiles"),
                    "historical_quantile_range_90": q_range,
                    "historical_iqr_50": pair_ref.get("iqr_range"),
                    "historical_win_rate": pair_ref.get("win_rate"),
                    "is_outlier": (delta < q_range[0] or delta > q_range[1]) if len(q_range) == 2 else False,
                }

            return {
                "probe_id": req.probe_id,
                "is_valid": parsed.get("is_valid", False),
                "parsed_tokens": parsed.get("parsed_tokens", []),
                "top_model": eval_res.get("top_model"),
                "posteriors": posteriors,
                "fitness": eval_res.get("independent_fitness", {}),
                "pairwise_diagnostic": pairwise_diagnostic,
            }

    @app.post("/api/evaluate")
    def evaluate(req: EvaluateRequest):
        items = [{"probe_id": s.probe_id, "raw_text": s.raw_text} for s in req.submissions]
        lam = req.positional_lambda if req.positional_lambda is not None else 0.5

        with state_lock:
            try:
                eval_res = evaluator.evaluate(items, positional_lambda=lam, n_boot=800)
            except Exception as e:
                raise HTTPException(status_code=400, detail=str(e))

            # Optional crowdsource collection with user consent & explicit ground truth
            saved_samples_count = 0
            claimed_model_clean = (req.claimed_model or "").strip()
            refitted = False

            if req.consent_to_collect and claimed_model_clean:
                # STRICT DEFENSE: Reject implicit guessing attribution!
                # Never attribute to eval_res["top_model"] automatically, which causes poisoning.
                duplicate_skip_indices = set()
                for dw in eval_res.get("duplicate_warnings") or []:
                    idxs = dw.get("indices") or []
                    if len(idxs) > 1:
                        duplicate_skip_indices.update(idxs[1:])

                batch_samples = []
                for idx, parsed_rec in enumerate(eval_res["parsed_submissions"]):
                    if not parsed_rec.get("is_valid", False):
                        continue
                    if idx in duplicate_skip_indices or parsed_rec.get("is_duplicate", False):
                        continue
                    batch_samples.append({
                        "model_name": claimed_model_clean,
                        "probe_id": parsed_rec["probe_id"],
                        "raw_text": parsed_rec["raw_text"],
                        "parsed_tokens": parsed_rec["parsed_tokens"],
                        "traits": parsed_rec.get("traits", {}),
                        "is_valid": parsed_rec["is_valid"],
                        "strictly_complied": parsed_rec["strictly_complied"],
                        "source_type": "user",
                        "weight": 0.2,
                    })

                if batch_samples:
                    existing_models = [m["name"] for m in db.list_models()]
                    if claimed_model_clean not in existing_models:
                        db.add_model(
                            name=claimed_model_clean,
                            display_name=claimed_model_clean,
                            provider="Community",
                            color="#8b5cf6",
                        )
                    db.add_samples_batch(batch_samples)
                    saved_samples_count = len(batch_samples)
                    evaluator.clear_cache()
                    db.invalidate_stats_cache()
                    clear_matrix_cache()
                    cluster_projector.fit()
                    refitted = True

            if not refitted:
                _ensure_cluster_fitted()

            # Project user submission to 2D cluster map (post-refit if new samples were persisted)
            post_weights = eval_res.get("robust_attribution", {}).get("posteriors") or eval_res.get("posteriors")
            user_point = cluster_projector.project_user_submission(
                eval_res["parsed_submissions"], posteriors=post_weights
            )
            cluster_data = cluster_projector.get_cluster_data(user_point=user_point)

            return {
                "evaluation": eval_res,
                "cluster_data": cluster_data,
                "saved_samples_count": saved_samples_count,
                "claimed_model": claimed_model_clean if saved_samples_count > 0 else None,
            }

    @app.post("/api/contribute")
    def contribute(req: ContributeRequest):
        probe = get_probe(req.probe_id)
        if not probe:
            raise HTTPException(status_code=400, detail="Invalid probe ID")

        parse_res = probe.parse(req.raw_text)
        if not parse_res["is_valid"]:
            raise HTTPException(status_code=400, detail="Response could not be parsed into a valid array")

        clean_model_name = req.model_name.strip()
        if not clean_model_name:
            raise HTTPException(status_code=400, detail="Model name cannot be empty")

        with state_lock:
            existing_models = [m["name"] for m in db.list_models()]
            if clean_model_name not in existing_models:
                db.add_model(
                    name=clean_model_name,
                    display_name=clean_model_name,
                    provider="Community",
                    color="#8b5cf6",
                )

            sample_id = db.add_sample(
                model_name=clean_model_name,
                probe_id=req.probe_id,
                raw_text=req.raw_text,
                parsed_tokens=parse_res["parsed_tokens"],
                traits=parse_res.get("traits", {}),
                is_valid=parse_res["is_valid"],
                strictly_complied=parse_res["strictly_complied"],
                source_type="user",
                weight=req.weight,
            )
            cluster_projector.fit()
            evaluator.clear_cache()
            db.invalidate_stats_cache()
            clear_matrix_cache()
            updated_stats = db.get_stats()

        return {
            "status": "success",
            "sample_id": sample_id,
            "parsed_tokens": parse_res["parsed_tokens"],
            "weight": req.weight,
            "updated_stats": updated_stats,
        }

    @app.get("/api/archive/export")
    def export_archive():
        try:
            with state_lock:
                ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                zip_bytes = export_archive_bundle(db)
            filename = f"statllm_archive_{ts}.zip"
            return Response(
                content=zip_bytes,
                media_type="application/zip",
                headers={
                    "Content-Disposition": f"attachment; filename={filename}",
                    "Access-Control-Expose-Headers": "Content-Disposition",
                },
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to export archive: {str(e)}")

    @app.post("/api/archive/import")
    async def import_archive(request: Request, mode: str = "merge"):
        expected_token = (
            admin_token.strip()
            if admin_token is not None
            else os.environ.get("STATLLM_ADMIN_TOKEN", "").strip()
        )
        if not expected_token:
            raise HTTPException(
                status_code=403,
                detail="Archive import is disabled unless STATLLM_ADMIN_TOKEN is configured",
            )

        provided_token = _extract_admin_token(request)
        if not provided_token or not hmac.compare_digest(
            provided_token.encode("utf-8"), expected_token.encode("utf-8")
        ):
            raise HTTPException(status_code=403, detail="Invalid or missing admin token")

        content_length_hdr = request.headers.get("content-length")
        if content_length_hdr is not None:
            try:
                if int(content_length_hdr) > MAX_ARCHIVE_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Archive payload exceeds maximum allowed size of 50 MB.",
                    )
            except ValueError:
                pass

        try:
            chunks: List[bytes] = []
            total_bytes = 0
            if hasattr(request, "stream"):
                async for chunk in request.stream():
                    total_bytes += len(chunk)
                    if total_bytes > MAX_ARCHIVE_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail="Archive payload exceeds maximum allowed size of 50 MB.",
                        )
                    chunks.append(chunk)
                content = b"".join(chunks)
            else:
                content = await request.body()
                if len(content) > MAX_ARCHIVE_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Archive payload exceeds maximum allowed size of 50 MB.",
                    )

            if not content:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")

            def _run_import() -> Dict[str, Any]:
                with state_lock:
                    res = import_archive_bundle(db, content, mode=mode)
                    cluster_projector.fit()
                    evaluator.clear_cache()
                    db.invalidate_stats_cache()
                    clear_matrix_cache()
                    return res

            # Execute heavy CPU & disk I/O in threadpool to prevent blocking the asyncio event loop
            return await asyncio.to_thread(_run_import)
        except HTTPException:
            raise
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Import failed: {str(e)}")

    return app


_default_app: Optional[FastAPI] = None


def __getattr__(name: str) -> Any:
    global _default_app
    if name == "app":
        if _default_app is None:
            _default_app = create_app()
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
