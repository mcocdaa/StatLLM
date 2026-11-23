"""
StatLLM Archive Manager.

Handles exporting and importing standardized .zip archive bundles for easy
migration, backup, and sharing of empirical baseline datasets.
"""

import io
import os
import json
import math
import sqlite3
import tempfile
import zipfile
import hashlib
from datetime import datetime, timezone
from typing import Dict, Any, List

from statllm.database import Database


ARCHIVE_FORMAT_VERSION = "1.0.0"
MAX_COMPRESSED_SIZE_BYTES = 50 * 1024 * 1024     # 50 MB
MAX_DECOMPRESSED_SIZE_BYTES = 200 * 1024 * 1024  # 200 MB

_CHECKSUM_KEY_MAP = {
    "models.json": "models_json_sha256",
    "samples.jsonl": "samples_jsonl_sha256",
    "statllm.db": "statllm_db_sha256",
}


def _read_zip_member_bounded(zf: zipfile.ZipFile, name: str, remaining_budget: int) -> bytes:
    """Streams a ZIP member with a strict cumulative decompressed byte cap to defeat ZIP bombs."""
    chunks: List[bytes] = []
    total = 0
    with zf.open(name, "r") as fp:
        while True:
            chunk = fp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > remaining_budget:
                raise ValueError(
                    f"Archive exceeds maximum decompressed size limit ({MAX_DECOMPRESSED_SIZE_BYTES // (1024 * 1024)} MB)."
                )
            chunks.append(chunk)
    return b"".join(chunks)


def _create_consistent_sqlite_snapshot(db: Database) -> bytes:
    """
    Creates a consistent, WAL-checkpointed standalone SQLite snapshot using SQLite's
    online backup API so exported binaries are never stale or corrupt under WAL mode.
    """
    tmp_backup_path = None
    try:
        fd, tmp_backup_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        with db._get_connection() as src_conn:
            src_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            dst_conn = sqlite3.connect(tmp_backup_path)
            try:
                src_conn.backup(dst_conn)
                dst_conn.execute("PRAGMA journal_mode=DELETE;")
                dst_conn.commit()
            finally:
                dst_conn.close()
        with open(tmp_backup_path, "rb") as f:
            return f.read()
    except Exception:
        return b""
    finally:
        if tmp_backup_path:
            for suffix in ("", "-wal", "-shm"):
                p = tmp_backup_path + suffix
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass


def export_archive_bundle(db: Database) -> bytes:
    """
    Exports the current database state into a self-contained ZIP archive.

    Contains:
      - manifest.json: Metadata, SHA-256 checksums for all bundled files, and dataset summary.
      - models.json: Candidate model configuration and visual palette.
      - samples.jsonl: Line-by-line raw, parsed, token-usage, and perturbation records.
      - statllm.db: Consistent WAL-checkpointed SQLite binary snapshot.
    """
    buf = io.BytesIO()
    models = db.list_models()
    samples = db.get_all_samples()
    stats = db.get_stats()
    token_usage = db.get_token_usage_stats()

    # Serialize models and full-metadata samples
    models_json_str = json.dumps(models, indent=2, ensure_ascii=False)

    samples_jsonl_lines = []
    for s in samples:
        rec = dict(s)
        rec.setdefault("prompt_tokens", 0)
        rec.setdefault("completion_tokens", 0)
        rec.setdefault("total_tokens", 0)
        rec.setdefault("perturbation_type", "none")
        rec.setdefault("perturbation_prefix", "")
        rec.setdefault("temperature", 0.8)
        rec.setdefault("created_at", None)
        samples_jsonl_lines.append(json.dumps(rec, ensure_ascii=False))
    samples_jsonl_str = "\n".join(samples_jsonl_lines) + ("\n" if samples_jsonl_lines else "")

    # Consistent WAL-checkpointed SQLite snapshot via online backup API
    db_bytes = _create_consistent_sqlite_snapshot(db)

    # Compute SHA-256 checksums for every bundled file
    models_bytes = models_json_str.encode("utf-8")
    samples_bytes = samples_jsonl_str.encode("utf-8")
    checksums = {
        "models_json_sha256": hashlib.sha256(models_bytes).hexdigest(),
        "samples_jsonl_sha256": hashlib.sha256(samples_bytes).hexdigest(),
    }
    if db_bytes:
        checksums["statllm_db_sha256"] = hashlib.sha256(db_bytes).hexdigest()

    manifest = {
        "format": "StatLLM-Archive-Bundle",
        "version": ARCHIVE_FORMAT_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "dataset_summary": {
            "total_samples": len(samples),
            "total_models": len(models),
            "official_samples": stats.get("official_samples", 0),
            "user_samples": stats.get("user_samples", 0),
            "grand_total_tokens": token_usage.get("overall", {}).get("grand_total_tokens", 0),
            "models": [m["name"] for m in models],
            "probe_breakdown": stats.get("probe_breakdown", [])
        },
        "checksums": checksums
    }
    manifest_json_str = json.dumps(manifest, indent=2, ensure_ascii=False)

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", manifest_json_str)
        zf.writestr("models.json", models_bytes)
        zf.writestr("samples.jsonl", samples_bytes)
        if db_bytes:
            zf.writestr("statllm.db", db_bytes)

    buf.seek(0)
    return buf.getvalue()


def import_archive_bundle(db: Database, zip_bytes: bytes, mode: str = "merge") -> Dict[str, Any]:
    """
    Imports a ZIP archive bundle into the database with strict integrity and safety checks.

    Modes:
      - 'merge': Appends new samples without deleting existing ones (skipping exact duplicates).
      - 'replace': Clears existing samples, token_counts, probe_matrices, and models, then restores.
    """
    if mode not in ("merge", "replace"):
        raise ValueError("Mode must be either 'merge' or 'replace'.")

    if not zip_bytes:
        raise ValueError("Archive payload is empty.")

    if len(zip_bytes) > MAX_COMPRESSED_SIZE_BYTES:
        raise ValueError(
            f"Archive exceeds maximum compressed size limit ({MAX_COMPRESSED_SIZE_BYTES // (1024 * 1024)} MB)."
        )

    buf = io.BytesIO(zip_bytes)
    if not zipfile.is_zipfile(buf):
        raise ValueError("Uploaded file is not a valid ZIP archive.")

    # Phase 1: Fully read, enforce ZIP-bomb bounds, verify SHA-256 checksums, and validate records
    # BEFORE performing any destructive mutations on `db`.
    with zipfile.ZipFile(buf, "r") as zf:
        infos = zf.infolist()
        declared_total = sum(info.file_size for info in infos)
        if declared_total > MAX_DECOMPRESSED_SIZE_BYTES:
            raise ValueError(
                f"Archive exceeds maximum decompressed size limit ({MAX_DECOMPRESSED_SIZE_BYTES // (1024 * 1024)} MB)."
            )

        namelist = [info.filename for info in infos if not info.is_dir()]
        if "manifest.json" not in namelist:
            raise ValueError("Invalid archive: missing manifest.json.")

        remaining_budget = MAX_DECOMPRESSED_SIZE_BYTES
        manifest_raw = _read_zip_member_bounded(zf, "manifest.json", remaining_budget)
        remaining_budget -= len(manifest_raw)

        try:
            manifest_data = json.loads(manifest_raw.decode("utf-8"))
        except Exception as e:
            raise ValueError(f"Invalid manifest.json: {e}") from e

        checksums = manifest_data.get("checksums")
        if not isinstance(checksums, dict):
            raise ValueError("Invalid archive: manifest.json is missing 'checksums' object.")

        # Read and verify SHA-256 checksum for every bundled file (other than manifest.json)
        member_bytes: Dict[str, bytes] = {}
        for name in namelist:
            if name == "manifest.json":
                continue
            raw_data = _read_zip_member_bounded(zf, name, remaining_budget)
            remaining_budget -= len(raw_data)
            member_bytes[name] = raw_data

            checksum_key = _CHECKSUM_KEY_MAP.get(name, name)
            expected_sha = checksums.get(checksum_key) or checksums.get(name)
            if not expected_sha or not isinstance(expected_sha, str):
                raise ValueError(f"Invalid archive: missing SHA-256 checksum for bundled file '{name}'.")
            actual_sha = hashlib.sha256(raw_data).hexdigest()
            if actual_sha.lower() != expected_sha.strip().lower():
                raise ValueError(
                    f"Archive integrity check failed for '{name}': SHA-256 mismatch "
                    f"(expected {expected_sha}, got {actual_sha})."
                )

    # Parse and validate models.json
    imported_models: List[Dict[str, Any]] = []
    if "models.json" in member_bytes:
        try:
            loaded_models = json.loads(member_bytes["models.json"].decode("utf-8"))
        except Exception as e:
            raise ValueError(f"Invalid models.json: {e}") from e
        if not isinstance(loaded_models, list):
            raise ValueError("Invalid models.json: expected a JSON array.")
        for m in loaded_models:
            if not isinstance(m, dict) or not str(m.get("name", "")).strip():
                raise ValueError("Invalid model entry in models.json: missing model 'name'.")
            imported_models.append(m)

    # Parse and validate samples.jsonl
    validated_samples: List[Dict[str, Any]] = []
    if "samples.jsonl" in member_bytes:
        lines = member_bytes["samples.jsonl"].decode("utf-8").splitlines()
        for line_no, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue
            try:
                s = json.loads(line)
            except Exception as e:
                raise ValueError(f"Invalid JSON in samples.jsonl line {line_no}: {e}") from e
            if not isinstance(s, dict):
                raise ValueError(f"Invalid record in samples.jsonl line {line_no}: expected JSON object.")

            model_name = str(s.get("model_name") or "").strip()
            probe_id = str(s.get("probe_id") or "").strip()
            if not model_name or not probe_id:
                raise ValueError(f"Invalid record in samples.jsonl line {line_no}: missing model_name or probe_id.")

            raw_weight = s.get("weight", 1.0)
            try:
                weight_val = float(raw_weight)
            except (TypeError, ValueError) as e:
                raise ValueError(f"Invalid weight in samples.jsonl line {line_no}: {raw_weight!r}") from e
            if not math.isfinite(weight_val) or not (0.0 < weight_val <= 1.0):
                raise ValueError(
                    f"Invalid weight {weight_val} in samples.jsonl line {line_no}: must satisfy 0.0 < weight <= 1.0."
                )

            raw_source = str(s.get("source_type", "official")).strip().lower()
            norm_source = "user" if raw_source == "user" else "official"

            if isinstance(s.get("parsed_tokens"), list):
                parsed_tokens = s["parsed_tokens"]
            else:
                try:
                    loaded_toks = json.loads(s.get("parsed_value", "[]"))
                    parsed_tokens = loaded_toks if isinstance(loaded_toks, list) else []
                except Exception:
                    parsed_tokens = []

            raw_temp = s.get("temperature", 0.8)
            try:
                temp_val = float(raw_temp) if raw_temp is not None else 0.8
            except (TypeError, ValueError):
                temp_val = 0.8

            validated_samples.append({
                "model_name": model_name,
                "probe_id": probe_id,
                "raw_text": str(s.get("raw_text", "")),
                "parsed_tokens": parsed_tokens,
                "is_valid": bool(s.get("is_valid", 1)),
                "strictly_complied": bool(s.get("strictly_complied", 1)),
                "source_type": norm_source,
                "weight": weight_val,
                "prompt_tokens": int(s.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(s.get("completion_tokens", 0) or 0),
                "total_tokens": int(s.get("total_tokens", 0) or 0),
                "perturbation_type": str(s.get("perturbation_type") or "none"),
                "perturbation_prefix": str(s.get("perturbation_prefix") or ""),
                "temperature": temp_val,
                "created_at": s.get("created_at") or None,
            })

    # Phase 2: Mutate database cleanly now that all validation has succeeded
    if mode == "replace":
        db.clear_all_data(include_models=True)

    for m in imported_models:
        db.add_model(
            name=str(m["name"]).strip(),
            display_name=str(m.get("display_name") or m["name"]).strip(),
            provider=str(m.get("provider") or ""),
            color=str(m.get("color") or "#38bdf8")
        )

    existing_signatures = set()
    if mode == "merge":
        for s in db.get_all_samples():
            existing_signatures.add((s["model_name"], s["probe_id"], s["raw_text"]))

    samples_to_insert: List[Dict[str, Any]] = []
    skipped_count = 0
    for s in validated_samples:
        sig = (s["model_name"], s["probe_id"], s["raw_text"])
        if mode == "merge" and sig in existing_signatures:
            skipped_count += 1
            continue
        samples_to_insert.append(s)
        existing_signatures.add(sig)

    imported_count = 0
    if samples_to_insert:
        db.add_samples_batch(samples_to_insert)
        imported_count = len(samples_to_insert)
        if mode == "merge":
            db.clear_probe_matrices_cache()

    # Synchronize token frequency indices and flush WAL back to main DB file (AGENTS.md Invariant #5)
    db.rebuild_token_counts()
    db.checkpoint_wal()

    final_stats = db.get_stats()
    return {
        "status": "success",
        "mode": mode,
        "archive_version": manifest_data.get("version", ARCHIVE_FORMAT_VERSION),
        "imported_samples": imported_count,
        "skipped_duplicates": skipped_count,
        "total_samples": final_stats.get("total_samples", 0),
        "official_samples": final_stats.get("official_samples", 0),
        "user_samples": final_stats.get("user_samples", 0)
    }
