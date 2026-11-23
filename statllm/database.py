"""
StatLLM Database Manager.

Maintains sample archives and weighted multi-token / sequence-trait frequency matrices.
"""

import os
import sqlite3
import json
from typing import Dict, Any, List, Tuple, Optional
from collections import defaultdict

from statllm.probes import compute_probe_traits, extract_token_features


class Database:
    def __init__(self, db_path: str = "statllm.db"):
        self.db_path = db_path
        self._cached_stats: Optional[Dict[str, Any]] = None
        self._cached_token_usage: Optional[Dict[str, Any]] = None
        self._cached_stats_sig: Optional[Tuple[Any, ...]] = None
        self._cached_token_usage_sig: Optional[Tuple[Any, ...]] = None
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=60.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def _init_db(self):
        """Initializes tables and indices."""
        with self._get_connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            cursor = conn.cursor()

            # Models table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS models (
                name TEXT PRIMARY KEY,
                provider TEXT,
                display_name TEXT,
                color TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """)

            # Raw samples table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                probe_id TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                parsed_value TEXT NOT NULL,       -- JSON serialized array
                is_valid INTEGER NOT NULL DEFAULT 1,
                strictly_complied INTEGER NOT NULL DEFAULT 1,
                source_type TEXT NOT NULL DEFAULT 'official',  -- 'official' or 'user'
                weight REAL NOT NULL DEFAULT 1.0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                perturbation_type TEXT NOT NULL DEFAULT 'none',
                perturbation_prefix TEXT NOT NULL DEFAULT '',
                temperature REAL NOT NULL DEFAULT 0.8,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """)

            # Ensure new columns exist on existing databases
            cursor.execute("PRAGMA table_info(samples)")
            existing_cols = {row["name"] for row in cursor.fetchall()}
            for col_name, col_type in [
                ("prompt_tokens", "INTEGER NOT NULL DEFAULT 0"),
                ("completion_tokens", "INTEGER NOT NULL DEFAULT 0"),
                ("total_tokens", "INTEGER NOT NULL DEFAULT 0"),
                ("perturbation_type", "TEXT NOT NULL DEFAULT 'none'"),
                ("perturbation_prefix", "TEXT NOT NULL DEFAULT ''"),
                ("temperature", "REAL NOT NULL DEFAULT 0.8")
            ]:
                if col_name not in existing_cols:
                    cursor.execute(f"ALTER TABLE samples ADD COLUMN {col_name} {col_type};")

            # Pre-aggregated token frequency table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS token_counts (
                model_name TEXT NOT NULL,
                probe_id TEXT NOT NULL,
                token TEXT NOT NULL,
                weighted_count REAL NOT NULL DEFAULT 0.0,
                PRIMARY KEY (model_name, probe_id, token)
            );
            """)

            cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_samples_model_probe
            ON samples (model_name, probe_id);
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS probe_matrices (
                probe_id TEXT PRIMARY KEY,
                matrix_json TEXT NOT NULL,
                mdi REAL NOT NULL DEFAULT 0.0,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """)

            conn.commit()

    def get_db_signature(self) -> Tuple[int, float, int, int, int]:
        """
        Lightweight logical database state signature:
        (sample_count, rounded_sum_weight, max_sample_id, token_count_rows, model_count).
        Reliably detects writes even within the same filesystem mtime tick.
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*), COALESCE(SUM(weight), 0.0), COALESCE(MAX(id), 0) FROM samples")
                s_cnt, s_weight, max_id = cursor.fetchone()
                cursor.execute("SELECT COUNT(*) FROM token_counts")
                tc_cnt = cursor.fetchone()[0]
                cursor.execute("SELECT COUNT(*) FROM models")
                m_cnt = cursor.fetchone()[0]
                return (
                    int(s_cnt),
                    round(float(s_weight), 6),
                    int(max_id),
                    int(tc_cnt),
                    int(m_cnt),
                )
        except Exception:
            return (0, 0.0, 0, 0, 0)

    def _get_db_signature(self) -> Tuple[Any, ...]:
        """Backward-compatible alias for get_db_signature()."""
        return self.get_db_signature()

    def checkpoint_wal(self):
        """Flushes WAL log back into main SQLite database file (AGENTS.md Invariant #5)."""
        with self._get_connection() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    def invalidate_stats_cache(self):
        """Invalidates in-memory cached statistics."""
        self._cached_stats = None
        self._cached_token_usage = None
        self._cached_stats_sig = None
        self._cached_token_usage_sig = None

    def add_model(self, name: str, display_name: str, provider: str = "", color: str = "#3b82f6"):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO models (name, provider, display_name, color)
            VALUES (?, ?, ?, ?)
            """, (name, provider, display_name, color))
            conn.commit()
        self.invalidate_stats_cache()

    def list_models(self) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM models ORDER BY name")
            rows = cursor.fetchall()
            return [dict(r) for r in rows]

    def add_sample(
        self,
        model_name: str,
        probe_id: str,
        raw_text: str,
        parsed_tokens: List[str],
        traits: Optional[Dict[str, Any]] = None,
        is_valid: bool = True,
        strictly_complied: bool = True,
        source_type: str = "official",
        weight: float = 1.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        perturbation_type: str = "none",
        perturbation_prefix: str = "",
        temperature: float = 0.8,
        created_at: Optional[str] = None
    ) -> int:
        """
        Adds a sample and immediately updates token_counts (only when is_valid is True)
        using compute_probe_traits() + extract_token_features() for 100% parity with rebuild_token_counts().
        """
        prompt_t = int(prompt_tokens or 0)
        comp_t = int(completion_tokens or 0)
        total_t = int(total_tokens or 0)
        if total_t == 0 and (prompt_t > 0 or comp_t > 0):
            total_t = prompt_t + comp_t
        parsed_json = json.dumps(parsed_tokens, ensure_ascii=False)
        norm_source = "user" if str(source_type).strip().lower() == "user" else "official"
        w = float(weight)
        temp_val = float(temperature) if temperature is not None else 0.8

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO samples
            (model_name, probe_id, raw_text, parsed_value, is_valid, strictly_complied, source_type, weight,
             prompt_tokens, completion_tokens, total_tokens, perturbation_type, perturbation_prefix, temperature, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE(?, CURRENT_TIMESTAMP))
            """, (
                model_name,
                probe_id,
                raw_text,
                parsed_json,
                1 if is_valid else 0,
                1 if strictly_complied else 0,
                norm_source,
                w,
                prompt_t,
                comp_t,
                total_t,
                str(perturbation_type or "none"),
                str(perturbation_prefix or ""),
                temp_val,
                created_at or None
            ))
            sample_id = cursor.lastrowid

            # Only increment token_counts for valid samples (matching rebuild_token_counts)
            if is_valid:
                canonical_traits = compute_probe_traits(probe_id, parsed_tokens)
                feat_deltas = defaultdict(float)
                for feat in extract_token_features(probe_id, parsed_tokens, canonical_traits):
                    feat_deltas[feat] += w

                if feat_deltas:
                    cursor.executemany("""
                    INSERT INTO token_counts (model_name, probe_id, token, weighted_count)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(model_name, probe_id, token) DO UPDATE SET
                    weighted_count = weighted_count + ?
                    """, [(model_name, probe_id, feat, dw, dw) for feat, dw in feat_deltas.items()])

            conn.commit()
            self.invalidate_stats_cache()
            return sample_id

    def add_samples_batch(self, samples_data: List[Dict[str, Any]]):
        """
        Batch inserts samples preserving all metadata columns and updates aggregated token counts
        (for valid samples only) using compute_probe_traits() + extract_token_features().
        """
        if not samples_data:
            return

        rows_to_insert = []
        token_deltas = defaultdict(float)

        for s in samples_data:
            m = s["model_name"]
            pid = s["probe_id"]
            is_valid = bool(s.get("is_valid", True))
            strictly_complied = bool(s.get("strictly_complied", True))
            norm_source = "user" if str(s.get("source_type", "official")).strip().lower() == "user" else "official"
            w = float(s.get("weight", 1.0))

            prompt_t = int(s.get("prompt_tokens", 0) or 0)
            comp_t = int(s.get("completion_tokens", 0) or 0)
            total_t = int(s.get("total_tokens", 0) or 0)
            if total_t == 0 and (prompt_t > 0 or comp_t > 0):
                total_t = prompt_t + comp_t

            pert_type = str(s.get("perturbation_type") or "none")
            pert_prefix = str(s.get("perturbation_prefix") or "")
            temp_val = float(s["temperature"]) if s.get("temperature") is not None else 0.8
            created_at = s.get("created_at") or None

            if isinstance(s.get("parsed_tokens"), list):
                tokens = s["parsed_tokens"]
                parsed_value = json.dumps(tokens, ensure_ascii=False)
            else:
                parsed_value = str(s.get("parsed_value", "[]"))
                try:
                    loaded = json.loads(parsed_value)
                    tokens = loaded if isinstance(loaded, list) else []
                except Exception:
                    tokens = []

            rows_to_insert.append({
                "model_name": m,
                "probe_id": pid,
                "raw_text": s.get("raw_text", ""),
                "parsed_value": parsed_value,
                "is_valid": 1 if is_valid else 0,
                "strictly_complied": 1 if strictly_complied else 0,
                "source_type": norm_source,
                "weight": w,
                "prompt_tokens": prompt_t,
                "completion_tokens": comp_t,
                "total_tokens": total_t,
                "perturbation_type": pert_type,
                "perturbation_prefix": pert_prefix,
                "temperature": temp_val,
                "created_at": created_at,
            })

            if is_valid:
                canonical_traits = compute_probe_traits(pid, tokens)
                for feat in extract_token_features(pid, tokens, canonical_traits):
                    token_deltas[(m, pid, feat)] += w

        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.executemany("""
            INSERT INTO samples
            (model_name, probe_id, raw_text, parsed_value, is_valid, strictly_complied, source_type, weight,
             prompt_tokens, completion_tokens, total_tokens, perturbation_type, perturbation_prefix, temperature, created_at)
            VALUES
            (:model_name, :probe_id, :raw_text, :parsed_value, :is_valid, :strictly_complied, :source_type, :weight,
             :prompt_tokens, :completion_tokens, :total_tokens, :perturbation_type, :perturbation_prefix, :temperature,
             COALESCE(:created_at, CURRENT_TIMESTAMP))
            """, rows_to_insert)

            if token_deltas:
                cursor.executemany("""
                INSERT INTO token_counts (model_name, probe_id, token, weighted_count)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(model_name, probe_id, token) DO UPDATE SET
                weighted_count = weighted_count + ?
                """, [(m, pid, tok, dw, dw) for (m, pid, tok), dw in token_deltas.items()])

            conn.commit()
            self.invalidate_stats_cache()

    def rebuild_token_counts(self):
        """Rebuilds token_counts table from all valid samples in database using canonical feature extractors."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM token_counts")
            cursor.execute("SELECT model_name, probe_id, parsed_value, weight FROM samples WHERE is_valid = 1")
            rows = cursor.fetchall()
            token_deltas = defaultdict(float)

            for row in rows:
                m = row["model_name"]
                pid = row["probe_id"]
                w = float(row["weight"])
                try:
                    tokens = json.loads(row["parsed_value"])
                    if not isinstance(tokens, list):
                        continue
                except Exception:
                    continue

                canonical_traits = compute_probe_traits(pid, tokens)
                for feat in extract_token_features(pid, tokens, canonical_traits):
                    token_deltas[(m, pid, feat)] += w

            if token_deltas:
                cursor.executemany("""
                INSERT INTO token_counts (model_name, probe_id, token, weighted_count)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(model_name, probe_id, token) DO UPDATE SET
                weighted_count = weighted_count + ?
                """, [(m, pid, tok, dw, dw) for (m, pid, tok), dw in token_deltas.items()])

            conn.commit()
            self.invalidate_stats_cache()

    def get_sample_count(self, model_name: str, probe_id: Optional[str] = None) -> int:
        """Returns the number of samples for a model and optional probe."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if probe_id:
                cursor.execute(
                    "SELECT count(*) FROM samples WHERE model_name = ? AND probe_id = ?",
                    (model_name, probe_id)
                )
            else:
                cursor.execute(
                    "SELECT count(*) FROM samples WHERE model_name = ?",
                    (model_name,)
                )
            return cursor.fetchone()[0]

    def get_all_model_probe_counts(self) -> Dict[str, Dict[str, Tuple[Dict[str, float], float]]]:
        """
        Loads the pre-aggregated token count matrix:
        res[model_name][probe_id] = (counts_dict, total_weight)
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT model_name, probe_id, token, weighted_count
            FROM token_counts
            """)

            res = defaultdict(lambda: defaultdict(lambda: [defaultdict(float), 0.0]))
            for row in cursor.fetchall():
                m = row["model_name"]
                p = row["probe_id"]
                tok = row["token"]
                w = float(row["weighted_count"])
                # Only count primary element tokens (exclude any derived token containing ':')
                if ":" not in tok:
                    res[m][p][0][tok] = w
                    res[m][p][1] += w
                else:
                    res[m][p][0][tok] = w

            final_res = {}
            for m, probes in res.items():
                final_res[m] = {}
                for p, (c_dict, tot) in probes.items():
                    final_res[m][p] = (dict(c_dict), float(tot))
            return final_res

    def clear_database(self):
        """Clears all data (samples, token_counts, probe_matrices, models) for reseeding."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM samples")
            cursor.execute("DELETE FROM token_counts")
            cursor.execute("DELETE FROM probe_matrices")
            cursor.execute("DELETE FROM models")
            conn.commit()
        self.invalidate_stats_cache()

    def clear_all_data(self, include_models: bool = False):
        """Wipes samples, token_counts, and probe_matrices (and optionally models) while preserving schema."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM samples")
            cursor.execute("DELETE FROM token_counts")
            cursor.execute("DELETE FROM probe_matrices")
            if include_models:
                cursor.execute("DELETE FROM models")
            conn.commit()
        self.invalidate_stats_cache()

    def clear_probe_matrices_cache(self):
        """Clears all cached rows from probe_matrices."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM probe_matrices")
            conn.commit()

    def get_stats(self) -> Dict[str, Any]:
        """Returns statistics of database (cached in-memory, auto-refreshed on db change)."""
        sig = self.get_db_signature()
        if self._cached_stats is not None and getattr(self, "_cached_stats_sig", None) == sig:
            return self._cached_stats

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM samples")
            total_samples = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM samples WHERE source_type IN ('official', 'official_api')")
            official_samples = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM samples WHERE source_type = 'user'")
            user_samples = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM token_counts WHERE token LIKE 'pos:%'")
            positional_token_count = cursor.fetchone()[0]

            cursor.execute("""
            SELECT model_name, COUNT(*) as count, SUM(weight) as weighted_count
            FROM samples
            GROUP BY model_name
            ORDER BY count DESC
            """)
            model_breakdown = [dict(r) for r in cursor.fetchall()]

            cursor.execute("""
            SELECT probe_id, COUNT(*) as count
            FROM samples
            GROUP BY probe_id
            """)
            probe_breakdown = [dict(r) for r in cursor.fetchall()]

            # Token usage summary
            cursor.execute("""
            SELECT
                COALESCE(SUM(prompt_tokens), 0) as total_prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) as total_completion_tokens,
                COALESCE(SUM(total_tokens), 0) as grand_total_tokens,
                COUNT(CASE WHEN total_tokens > 0 THEN 1 END) as recorded_api_calls
            FROM samples
            """)
            token_usage = dict(cursor.fetchone())

            cursor.execute("""
            SELECT perturbation_type, COUNT(*) as count
            FROM samples
            GROUP BY perturbation_type
            ORDER BY count DESC
            """)
            perturbation_breakdown = [dict(r) for r in cursor.fetchall()]

            res = {
                "total_samples": total_samples,
                "official_samples": official_samples,
                "user_samples": user_samples,
                "positional_token_count": positional_token_count,
                "model_breakdown": model_breakdown,
                "probe_breakdown": probe_breakdown,
                "token_usage": token_usage,
                "perturbation_breakdown": perturbation_breakdown
            }
            self._cached_stats = res
            self._cached_stats_sig = sig
            return res

    def get_token_usage_stats(self) -> Dict[str, Any]:
        """Returns detailed breakdown of tokens consumed by model and perturbation (cached, auto-refreshed)."""
        sig = self.get_db_signature()
        if self._cached_token_usage is not None and getattr(self, "_cached_token_usage_sig", None) == sig:
            return self._cached_token_usage

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT
                COALESCE(SUM(prompt_tokens), 0) as total_prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) as total_completion_tokens,
                COALESCE(SUM(total_tokens), 0) as grand_total_tokens,
                COUNT(CASE WHEN total_tokens > 0 THEN 1 END) as recorded_api_calls,
                COUNT(*) as total_samples
            FROM samples
            """)
            overall = dict(cursor.fetchone())

            cursor.execute("""
            SELECT
                model_name,
                COUNT(*) as sample_count,
                COUNT(CASE WHEN total_tokens > 0 THEN 1 END) as api_call_count,
                COALESCE(SUM(prompt_tokens), 0) as prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) as completion_tokens,
                COALESCE(SUM(total_tokens), 0) as total_tokens
            FROM samples
            GROUP BY model_name
            ORDER BY total_tokens DESC
            """)
            by_model = [dict(r) for r in cursor.fetchall()]

            cursor.execute("""
            SELECT
                perturbation_type,
                COUNT(*) as sample_count,
                COALESCE(SUM(total_tokens), 0) as total_tokens
            FROM samples
            GROUP BY perturbation_type
            ORDER BY sample_count DESC
            """)
            by_perturbation = [dict(r) for r in cursor.fetchall()]

            res = {
                "overall": overall,
                "by_model": by_model,
                "by_perturbation": by_perturbation
            }
            self._cached_token_usage = res
            self._cached_token_usage_sig = sig
            return res

    def get_all_samples(self) -> List[Dict[str, Any]]:
        """Returns all sample records ordered by ID."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM samples ORDER BY id ASC")
            return [dict(r) for r in cursor.fetchall()]

    def get_probe_matrix_cache(self, probe_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves precomputed matrix dictionary for a specific probe."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT matrix_json FROM probe_matrices WHERE probe_id = ?", (probe_id,))
            row = cursor.fetchone()
            if row and row["matrix_json"]:
                try:
                    return json.loads(row["matrix_json"])
                except Exception:
                    return None
            return None

    def set_probe_matrix_cache(self, probe_id: str, matrix_dict: Dict[str, Any], mdi: float = 0.0):
        """Saves or updates precomputed matrix dictionary for a specific probe."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO probe_matrices (probe_id, matrix_json, mdi, updated_at)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            """, (probe_id, json.dumps(matrix_dict), float(mdi)))
            conn.commit()

    def get_all_probe_matrices_cache(self) -> Dict[str, Dict[str, Any]]:
        """Retrieves all precomputed probe matrices in a single fast query."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT probe_id, matrix_json FROM probe_matrices")
            rows = cursor.fetchall()
            result = {}
            for r in rows:
                try:
                    result[r["probe_id"]] = json.loads(r["matrix_json"])
                except Exception:
                    continue
            return result
