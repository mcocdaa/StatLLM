"""
StatLLM 2D Pairwise Margin Matrix & Single-Probe Discrimination Diagnostics.
"""

import json
import math
import os
from collections import defaultdict
from typing import Dict, Any, List, Optional, Tuple

import numpy as np

from statllm.database import Database
from statllm.engine import LikelihoodEvaluator
from statllm.likelihood import (
    EXACT_PROBE_VOCAB_SIZES,
    _is_valid_big5,
    _is_valid_cvc,
)
from statllm.probes import get_probe, ALL_PROBES

_MATRIX_CACHE_SCHEMA_VERSION = 2

# Scoped caches keyed by (abs_db_path, probe_id, lam, beta, db_sig) and (abs_db_path, lam, beta, db_sig)
_MATRIX_CACHE: Dict[Tuple[str, str, float, float, Any], Dict[str, Any]] = {}
_RANKING_CACHE: Dict[Tuple[str, float, float, Any], List[Dict[str, Any]]] = {}


def _get_db_signature(db: Database) -> Any:
    fn = getattr(db, "get_db_signature", None)
    if callable(fn):
        return fn()
    fn_priv = getattr(db, "_get_db_signature", None)
    if callable(fn_priv):
        return fn_priv()
    return None


def _extract_features_for_loo(
    probe_id: str,
    tokens: List[Any],
    traits: Dict[str, Any],
) -> List[str]:
    """
    Returns all feature keys incremented in token_counts for a sample so LOO subtraction
    removes the exact sample weight `w` from every feature key.
    Delegates to statllm.probes.extract_token_features when available, with an exact fallback.
    """
    import statllm.probes as probes_mod

    ext_fn = getattr(probes_mod, "extract_token_features", None)
    if callable(ext_fn):
        return list(ext_fn(probe_id, [str(t) for t in tokens], traits))

    feats: List[str] = []
    for idx, tok in enumerate(tokens):
        raw_str = str(tok)
        t_str = raw_str.strip().lower() if probe_id == "arr_pseudo_cvc5" else raw_str
        feats.append(t_str)
        feats.append(f"pos:{idx}:{t_str}")
        if t_str != raw_str:
            # Also cover legacy non-lowercased primary keys if present in pre-rebuild DB
            feats.append(raw_str)
            feats.append(f"pos:{idx}:{raw_str}")

        if probe_id == "arr_int_big5":
            if _is_valid_big5(t_str):
                d = len(t_str)
                pref = t_str[:2]
                feats.append(f"len:{d}")
                feats.append(f"lpref:{d}:{pref}")
                feats.append(f"pos_lpref:{idx}:{d}:{pref}")
            if len(t_str) >= 2:
                feats.append(f"pref:{t_str[:2]}")
                feats.append(f"pos_pref:{idx}:{t_str[:2]}")
            if len(t_str) >= 1:
                feats.append(f"lead:{t_str[0]}")
        elif probe_id == "arr_pseudo_cvc5" and len(t_str) == 3:
            if _is_valid_cvc(t_str) or (t_str[0].isalpha() and t_str[1].isalpha() and t_str[2].isalpha()):
                feats.append(f"init:{t_str[0]}")
                feats.append(f"vow:{t_str[1]}")
                feats.append(f"coda:{t_str[2]}")

    if traits:
        if "has_duplicates" in traits:
            feats.append(f"trait:has_dup_{traits['has_duplicates']}")
        if "is_sorted" in traits:
            feats.append(f"trait:is_sorted_{traits['is_sorted']}")
        if "has_consecutive" in traits and traits["has_consecutive"] is not None:
            feats.append(f"trait:consec_{traits['has_consecutive']}")
        if "canonical_perm" in traits and traits["canonical_perm"] != "INVALID":
            feats.append(f"perm:{traits['canonical_perm']}")

    return feats


def _is_db_cache_valid(cached: Optional[Dict[str, Any]], lam: float, beta: float, db_sig: Any) -> bool:
    if not cached or not isinstance(cached, dict):
        return False
    meta = cached.get("_cache_meta")
    if not isinstance(meta, dict):
        return False
    if meta.get("schema_version") != _MATRIX_CACHE_SCHEMA_VERSION:
        return False
    if round(float(meta.get("lam", -1.0)), 4) != round(lam, 4):
        return False
    if round(float(meta.get("beta", -1.0)), 4) != round(beta, 4):
        return False
    if db_sig is not None:
        expected_sig = list(db_sig) if isinstance(db_sig, tuple) else db_sig
        if meta.get("db_sig") != expected_sig:
            return False
    return True


def get_probe_matrix(
    db: Database,
    evaluator: LikelihoodEvaluator,
    probe_id: str,
    force_refresh: bool = False,
    persist_cache: bool = True,
) -> Dict[str, Any]:
    """
    Computes or retrieves cached 2D Pairwise Posterior Margin Matrix
    for a specific probe across all empirical baseline samples using strict
    weight-aware Leave-One-Out (LOO) cross-validation at `evaluator.positional_lambda`.
    """
    global _MATRIX_CACHE
    abs_db_path = os.path.abspath(db.db_path)
    lam = round(float(getattr(evaluator, "positional_lambda", 0.5)), 4)
    beta = round(float(getattr(evaluator, "beta", 0.25)), 4)
    db_sig = _get_db_signature(db)
    cache_key = (abs_db_path, probe_id, lam, beta, db_sig)

    if not force_refresh and cache_key in _MATRIX_CACHE:
        return _MATRIX_CACHE[cache_key]

    if not force_refresh:
        db_cached = db.get_probe_matrix_cache(probe_id)
        if _is_db_cache_valid(db_cached, lam, beta, db_sig):
            _MATRIX_CACHE[cache_key] = db_cached
            return db_cached

    probe = get_probe(probe_id)
    if not probe:
        raise ValueError(f"Unknown probe ID: {probe_id}")

    with db._get_connection() as conn:
        c = conn.cursor()
        c.execute(
            "SELECT model_name, raw_text, parsed_value, weight FROM samples WHERE is_valid = 1 AND probe_id = ?",
            (probe_id,),
        )
        rows = c.fetchall()

    data = defaultdict(list)
    for r in rows:
        data[r["model_name"]].append((r["raw_text"], r["parsed_value"], float(r["weight"])))

    models = sorted(list(data.keys()))
    matrix: Dict[str, Dict[str, Any]] = {}
    pair_details: List[Dict[str, Any]] = []
    all_margins: List[float] = []
    all_margins_2class: List[float] = []
    all_win_rates: List[float] = []

    full_counts = db.get_all_model_probe_counts()
    import statllm.probes as probes_mod
    compute_traits_fn = getattr(probes_mod, "compute_probe_traits", None)

    exact_v = EXACT_PROBE_VOCAB_SIZES.get(probe_id, max(1, probe.element_vocab_size))

    # Precompute full-profile lookup structures once per model for O(1) scoring of competitors
    full_precomp: Dict[str, Dict[str, Any]] = {}
    for mod in models:
        mod_cd, mod_tot = full_counts.get(mod, {}).get(probe_id, ({}, 0.0))
        if mod_tot > 0.0:
            full_precomp[mod] = evaluator._get_or_build_precomp(mod_cd, probe_id)

    for mA in models:
        s_list = data[mA]
        c_dict, tot = full_counts.get(mA, {}).get(probe_id, ({}, 0.0))
        posts_list = []
        lls_list = []

        for raw, parsed_json, sample_w in s_list:
            w = max(0.0, float(sample_w))
            tokens: Optional[List[Any]] = None
            try:
                loaded = json.loads(parsed_json) if parsed_json else None
                if isinstance(loaded, list) and len(loaded) > 0:
                    tokens = loaded
            except Exception:
                tokens = None

            parse_res = probe.parse(raw)
            if tokens is None:
                tokens = parse_res.get("parsed_tokens", [])
            if callable(compute_traits_fn):
                traits = compute_traits_fn(probe_id, [str(t) for t in tokens])
            else:
                traits = parse_res.get("traits", {})

            # Strict weight-aware Leave-One-Out subtraction for every emitted feature
            c_oos = dict(c_dict)
            for feat in _extract_features_for_loo(probe_id, tokens, traits):
                if feat in c_oos:
                    c_oos[feat] = max(0.0, c_oos[feat] - w)

            oos_tot = max(0.0, tot - w * len(tokens))
            oos_pre = evaluator._get_or_build_precomp(c_oos, probe_id) if oos_tot > 0.0 else None

            record = {
                "probe_id": probe_id,
                "parsed_tokens": tokens,
                "traits": traits,
                "element_vocab_size": exact_v,
                "expected_length": probe.expected_length,
            }

            lls = {}
            for mod in models:
                if mod == mA:
                    mod_cd, mod_tot, mod_pre = c_oos, oos_tot, oos_pre
                else:
                    mod_cd, raw_mod_tot = full_counts.get(mod, {}).get(probe_id, ({}, 0.0))
                    mod_tot = raw_mod_tot if raw_mod_tot > 0.0 else 0.0
                    mod_pre = full_precomp.get(mod)
                rec_ll, _, _ = evaluator._score_record_for_model(record, mod_cd, mod_tot, lam=lam, precomp=mod_pre)
                lls[mod] = rec_ll

            lls_list.append(lls)
            posts_list.append(evaluator._log_likelihoods_to_posteriors(lls))

        matrix[mA] = {}
        for mB in models:
            if mA == mB:
                continue
            diffs = [p.get(mA, 0.0) - p.get(mB, 0.0) for p in posts_list]
            # K-invariant 2-class Bayes margin: 2 * P(mA | {mA, mB}) - 1 = tanh((LL(mA) - LL(mB)) / 2)
            diffs_2class = [
                math.tanh(max(-30.0, min(30.0, (ll_map[mA] - ll_map[mB]) / 2.0)))
                for ll_map in lls_list
            ]

            d_arr = np.array(diffs, dtype=np.float64)
            d2_arr = np.array(diffs_2class, dtype=np.float64)
            n = len(d_arr)

            mean_d = float(np.mean(d_arr)) if n > 0 else 0.0
            mean_d2 = float(np.mean(d2_arr)) if n > 0 else 0.0
            med_d = float(np.median(d_arr)) if n > 0 else 0.0
            std_d = float(np.std(d_arr, ddof=1)) if n > 1 else 0.0
            se = std_d / math.sqrt(n) if n > 0 else 0.0
            mean_ci = [
                round(max(-1.0, mean_d - 1.96 * se), 4),
                round(min(1.0, mean_d + 1.96 * se), 4),
            ]
            win_r = float(np.mean(d_arr > 0)) if n > 0 else 0.0

            p025 = float(np.percentile(d_arr, 2.5)) if n > 0 else 0.0
            p05 = float(np.percentile(d_arr, 5)) if n > 0 else 0.0
            p25 = float(np.percentile(d_arr, 25)) if n > 0 else 0.0
            p75 = float(np.percentile(d_arr, 75)) if n > 0 else 0.0
            p95 = float(np.percentile(d_arr, 95)) if n > 0 else 0.0
            p975 = float(np.percentile(d_arr, 97.5)) if n > 0 else 0.0

            pair_info = {
                "true_model": mA,
                "comp_model": mB,
                "mean_margin": round(mean_d, 4),
                "mean_margin_2class": round(mean_d2, 4),
                "median_margin": round(med_d, 4),
                "quantiles": {
                    "p025": round(p025, 4),
                    "p05": round(p05, 4),
                    "p25": round(p25, 4),
                    "p50": round(med_d, 4),
                    "p75": round(p75, 4),
                    "p95": round(p95, 4),
                    "p975": round(p975, 4),
                },
                "p05_p95_range": [round(p05, 4), round(p95, 4)],
                "iqr_range": [round(p25, 4), round(p75, 4)],
                "mean_ci_95": mean_ci,
                "ci_95": [round(p025, 4), round(p975, 4)],
                "win_rate": round(win_r, 4),
                "samples_count": n,
            }
            matrix[mA][mB] = pair_info
            pair_details.append(pair_info)
            all_margins.append(mean_d)
            all_margins_2class.append(mean_d2)
            all_win_rates.append(win_r)

    pair_details.sort(key=lambda x: x["mean_margin"])
    top_blind_spots = pair_details[:5] if pair_details else []
    worst_pair = [top_blind_spots[0]["true_model"], top_blind_spots[0]["comp_model"]] if top_blind_spots else []

    avg_m = float(np.mean(all_margins)) if all_margins else 0.0
    avg_m2 = float(np.mean(all_margins_2class)) if all_margins_2class else 0.0
    avg_w = float(np.mean(all_win_rates)) if all_win_rates else 0.0
    n_pairs = len(all_margins)
    inv_count = int(np.sum(np.array(all_margins) < 0)) if n_pairs > 0 else 0
    inv_rate = inv_count / n_pairs if n_pairs > 0 else 0.0
    inv_count_2 = int(np.sum(np.array(all_margins_2class) < 0)) if n_pairs > 0 else 0
    inv_rate_2 = inv_count_2 / n_pairs if n_pairs > 0 else 0.0

    # K-class Matrix Discrimination Index (MDI)
    mdi = round(100.0 * avg_w * max(0.0, avg_m) * (1.0 - inv_rate), 2)
    # K-invariant 2-class Pairwise MDI (remains comparable as total model count K grows)
    pairwise_mdi_2class = round(100.0 * avg_w * max(0.0, avg_m2) * (1.0 - inv_rate_2), 2)
    tier = "S" if mdi >= 80.0 else ("A" if mdi >= 30.0 else ("B" if mdi >= 10.0 else ("C" if mdi >= 5.0 else "D")))

    sig_serializable = list(db_sig) if isinstance(db_sig, tuple) else db_sig
    res_payload = {
        "probe_id": probe_id,
        "title": probe.title,
        "mdi": mdi,
        "pairwise_mdi_2class": pairwise_mdi_2class,
        "tier": tier,
        "positional_lambda": lam,
        "overall_avg_margin": round(avg_m, 4),
        "overall_avg_margin_2class": round(avg_m2, 4),
        "overall_median_margin": round(float(np.median(all_margins)), 4) if all_margins else 0.0,
        "overall_win_rate": round(avg_w, 4),
        "min_bottleneck_margin": round(float(np.min(all_margins)), 4) if all_margins else 0.0,
        "bottleneck_pair": worst_pair,
        "inversions_count": inv_count,
        "inversion_rate": round(inv_rate, 4),
        "models": models,
        "matrix": matrix,
        "top_blind_spots": top_blind_spots,
        "_cache_meta": {
            "schema_version": _MATRIX_CACHE_SCHEMA_VERSION,
            "lam": lam,
            "beta": beta,
            "db_sig": sig_serializable,
        },
    }
    if persist_cache:
        db.set_probe_matrix_cache(probe_id, res_payload, mdi)
    _MATRIX_CACHE[cache_key] = res_payload
    return res_payload


def rank_probes_by_discrimination(
    db: Database,
    evaluator: LikelihoodEvaluator,
    probe_ids: Optional[List[str]] = None,
    force_refresh: bool = False,
) -> List[Dict[str, Any]]:
    """
    Computes MDI and K-invariant 2-class Pairwise MDI for specified or all available
    probes in the database, returning a sorted ranking list (highest MDI first).
    """
    global _RANKING_CACHE
    is_default_all = probe_ids is None
    abs_db_path = os.path.abspath(db.db_path)
    lam = round(float(getattr(evaluator, "positional_lambda", 0.5)), 4)
    beta = round(float(getattr(evaluator, "beta", 0.25)), 4)
    db_sig = _get_db_signature(db)
    rank_key = (abs_db_path, lam, beta, db_sig)

    if not force_refresh and is_default_all and rank_key in _RANKING_CACHE:
        return _RANKING_CACHE[rank_key]

    target_pids: List[str]
    if is_default_all:
        with db._get_connection() as conn:
            c = conn.cursor()
            c.execute("SELECT DISTINCT probe_id FROM samples WHERE is_valid = 1")
            db_pids = [r[0] for r in c.fetchall()]
            target_pids = [pid for pid in db_pids if pid in ALL_PROBES]
    else:
        target_pids = list(probe_ids)

    all_cached = db.get_all_probe_matrices_cache() if not force_refresh else {}
    ranked = []
    for pid in target_pids:
        try:
            cache_key = (abs_db_path, pid, lam, beta, db_sig)
            m = None if force_refresh else _MATRIX_CACHE.get(cache_key)
            if m is None and not force_refresh:
                db_m = all_cached.get(pid)
                if _is_db_cache_valid(db_m, lam, beta, db_sig):
                    m = db_m
                    _MATRIX_CACHE[cache_key] = m
            if m is None:
                m = get_probe_matrix(db, evaluator, pid, force_refresh=force_refresh)
            ranked.append({
                "probe_id": pid,
                "title": m["title"],
                "mdi": m["mdi"],
                "pairwise_mdi_2class": m.get("pairwise_mdi_2class", m["mdi"]),
                "tier": m["tier"],
                "overall_win_rate": m["overall_win_rate"],
                "overall_avg_margin": m["overall_avg_margin"],
                "overall_avg_margin_2class": m.get("overall_avg_margin_2class", m["overall_avg_margin"]),
                "overall_median_margin": m["overall_median_margin"],
                "min_bottleneck_margin": m["min_bottleneck_margin"],
                "bottleneck_pair": m["bottleneck_pair"],
                "inversions_count": m["inversions_count"],
            })
        except Exception:
            continue

    ranked.sort(key=lambda x: x["mdi"], reverse=True)
    for rank, item in enumerate(ranked, 1):
        item["rank"] = rank

    if is_default_all:
        _RANKING_CACHE[rank_key] = ranked

    return ranked


def warm_up_matrix_cache(db: Database):
    """Loads valid precomputed probe matrices from database into scoped memory cache."""
    global _MATRIX_CACHE
    try:
        abs_db_path = os.path.abspath(db.db_path)
        db_sig = _get_db_signature(db)
        all_cached = db.get_all_probe_matrices_cache()
        for pid, payload in all_cached.items():
            meta = payload.get("_cache_meta") if isinstance(payload, dict) else None
            if not isinstance(meta, dict):
                continue
            if meta.get("schema_version") != _MATRIX_CACHE_SCHEMA_VERSION:
                continue
            cached_lam = round(float(meta.get("lam", 0.5)), 4)
            cached_beta = round(float(meta.get("beta", 0.25)), 4)
            expected_sig = list(db_sig) if isinstance(db_sig, tuple) else db_sig
            if db_sig is None or meta.get("db_sig") == expected_sig:
                _MATRIX_CACHE[(abs_db_path, pid, cached_lam, cached_beta, db_sig)] = payload
    except Exception:
        pass


def clear_matrix_cache():
    """Clears in-memory cache of pairwise matrices and rankings."""
    global _MATRIX_CACHE, _RANKING_CACHE
    _MATRIX_CACHE.clear()
    _RANKING_CACHE.clear()
