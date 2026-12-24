"""
Build precomputed LOO-CV probe calibration weights and empirical downside tail
stability matrix for StatLLM.

Learns per-probe scalar log-linear pooling weights w_p in
[CALIBRATION_WEIGHT_MIN, CALIBRATION_WEIGHT_MAX] = [0.15, 1.50] by minimizing
the 4-term composite Leave-One-Out Cross-Validation (LOO-CV) objective:
    J(w) = 0.55 * NLL_core5(w)
         + 0.30 * NLL_all12(w)
         + 0.15 * mean_p NLL_single_p(w_p)
         + 0.01 * mean_p (w_p - 1.0)^2
(weights imported directly from statllm.pooling as the single source of truth).
"""

import argparse
import json
import pprint
from collections import defaultdict
from typing import Dict, Any, List, Tuple

import numpy as np

from statllm.database import Database
from statllm.engine import LikelihoodEvaluator
from statllm.likelihood import EXACT_PROBE_VOCAB_SIZES
from statllm.matrix import get_probe_matrix, _extract_features_for_loo
from statllm.pooling import (
    CALIBRATION_OBJECTIVE_WEIGHTS,
    CALIBRATION_WEIGHT_MAX,
    CALIBRATION_WEIGHT_MIN,
)
from statllm.probes import ALL_PROBES, PROBES, get_probe


WEIGHT_MIN = CALIBRATION_WEIGHT_MIN
WEIGHT_MAX = CALIBRATION_WEIGHT_MAX


def _collect_loo_probe_lls(
    db: Database,
    evaluator: LikelihoodEvaluator,
    probe_ids: List[str],
) -> Tuple[List[str], Dict[str, Dict[str, List[np.ndarray]]]]:
    """
    Computes weight-aware Leave-One-Out log-likelihood vectors (shape K,)
    for every valid sample of every probe across all models in db.
    """
    import statllm.probes as probes_mod

    compute_traits_fn = getattr(probes_mod, "compute_probe_traits", None)
    models = sorted(m["name"] for m in db.list_models())
    full_counts = db.get_all_model_probe_counts()
    lam = evaluator.positional_lambda

    with db._get_connection() as conn:
        c = conn.cursor()
        c.execute(
            "SELECT model_name, probe_id, raw_text, parsed_value, weight "
            "FROM samples WHERE is_valid = 1 ORDER BY id ASC"
        )
        rows = c.fetchall()

    samples_by_pm = defaultdict(lambda: defaultdict(list))
    for r in rows:
        pid = r["probe_id"]
        if pid in probe_ids:
            samples_by_pm[pid][r["model_name"]].append(
                (r["raw_text"], r["parsed_value"], float(r["weight"]))
            )

    loo_lls: Dict[str, Dict[str, List[np.ndarray]]] = {
        pid: {m: [] for m in models} for pid in probe_ids
    }

    for pid in probe_ids:
        probe = get_probe(pid)
        if not probe:
            continue
        exact_v = EXACT_PROBE_VOCAB_SIZES.get(pid, max(1, probe.element_vocab_size))

        # Precompute full profiles per model for this probe
        full_pre = {}
        for mod in models:
            mod_cd, mod_tot = full_counts.get(mod, {}).get(pid, ({}, 0.0))
            if mod_tot > 0.0:
                full_pre[mod] = evaluator._get_or_build_precomp(mod_cd, pid)

        for m_true in models:
            c_dict, tot = full_counts.get(m_true, {}).get(pid, ({}, 0.0))
            for raw, parsed_json, sample_w in samples_by_pm[pid].get(m_true, []):
                w = max(0.0, float(sample_w))
                tokens = None
                try:
                    loaded = json.loads(parsed_json) if parsed_json else None
                    if isinstance(loaded, list) and loaded:
                        tokens = loaded
                except Exception:
                    tokens = None

                parse_res = probe.parse(raw)
                if tokens is None:
                    tokens = parse_res.get("parsed_tokens", [])
                if callable(compute_traits_fn):
                    traits = compute_traits_fn(pid, [str(t) for t in tokens])
                else:
                    traits = parse_res.get("traits", {})

                c_oos = dict(c_dict)
                for feat in _extract_features_for_loo(pid, tokens, traits):
                    if feat in c_oos:
                        c_oos[feat] = max(0.0, c_oos[feat] - w)
                oos_tot = max(0.0, tot - w * len(tokens))
                oos_pre = evaluator._get_or_build_precomp(c_oos, pid) if oos_tot > 0.0 else None

                record = {
                    "probe_id": pid,
                    "parsed_tokens": tokens,
                    "traits": traits,
                    "element_vocab_size": exact_v,
                    "expected_length": probe.expected_length,
                }

                ll_vec = np.zeros(len(models), dtype=np.float64)
                for mi, mod in enumerate(models):
                    if mod == m_true:
                        mod_cd, mod_tot, mod_pre = c_oos, oos_tot, oos_pre
                    else:
                        mod_cd, raw_mod_tot = full_counts.get(mod, {}).get(pid, ({}, 0.0))
                        mod_tot = raw_mod_tot if raw_mod_tot > 0.0 else 0.0
                        mod_pre = full_pre.get(mod)
                    rec_ll, _, _ = evaluator._score_record_for_model(
                        record, mod_cd, mod_tot, lam=lam, precomp=mod_pre
                    )
                    ll_vec[mi] = rec_ll
                loo_lls[pid][m_true].append(ll_vec)

    return models, loo_lls


def _multi_probe_nll(
    w_vec: np.ndarray,
    ep_ll_tensor: np.ndarray,
    ep_y: np.ndarray,
) -> float:
    """Computes average multiclass NLL for episode tensor (N, P, K) under weights w_vec (P,)."""
    if len(ep_y) == 0:
        return 0.0
    tot_ll = np.tensordot(ep_ll_tensor, w_vec, axes=([1], [0]))  # (N, K)
    max_ll = np.max(tot_ll, axis=1, keepdims=True)
    shifted = tot_ll - max_ll
    log_z = np.log(np.sum(np.exp(shifted), axis=1))
    nll_vals = -(shifted[np.arange(len(ep_y)), ep_y] - log_z)
    return float(np.mean(nll_vals))


def learn_calibration_weights(
    db: Database,
    evaluator: LikelihoodEvaluator,
    probe_ids: List[str],
) -> Dict[str, float]:
    """
    Learns per-probe scalar calibration weights w_p in [0.15, 1.50] minimizing
    composite LOO-CV NLL across:
      - Core 5-probe evaluation episodes (primary workload),
      - Full 12-probe evaluation episodes (calibrating exploratory probes jointly),
      - Mild single-probe NLL & L2 regularization toward 1.0 (preventing extreme weights).
    Uses scipy.optimize.minimize (L-BFGS-B) when available with a pure-NumPy coordinate-descent fallback.
    """
    models, loo_lls = _collect_loo_probe_lls(db, evaluator, probe_ids)
    K = len(models)
    P = len(probe_ids)
    if K < 2 or P == 0:
        return {pid: 1.0 for pid in probe_ids}

    pid_to_idx = {pid: i for i, pid in enumerate(probe_ids)}
    core_pids = [pid for pid in PROBES.keys() if pid in pid_to_idx]

    # Build deterministic balanced multi-probe episode tensors (4 random shuffles + aligned order)
    rng = np.random.default_rng(2026)

    def _build_episode_tensor(subset_pids: List[str], n_shuffles: int = 4) -> Tuple[np.ndarray, np.ndarray]:
        eps = []
        ys = []
        sub_idxs = [pid_to_idx[p] for p in subset_pids]
        for mi, m in enumerate(models):
            counts = [len(loo_lls[p][m]) for p in subset_pids]
            n_min = min(counts) if counts else 0
            if n_min == 0:
                continue
            for shuf in range(n_shuffles):
                orders = [
                    np.arange(len(loo_lls[p][m])) if shuf == 0 else rng.permutation(len(loo_lls[p][m]))
                    for p in subset_pids
                ]
                for i in range(n_min):
                    mat = np.zeros((P, K), dtype=np.float64)
                    for local_j, pid in enumerate(subset_pids):
                        mat[sub_idxs[local_j]] = loo_lls[pid][m][int(orders[local_j][i])]
                    eps.append(mat)
                    ys.append(mi)
        if not eps:
            return np.zeros((0, P, K), dtype=np.float64), np.zeros((0,), dtype=np.int64)
        return np.array(eps, dtype=np.float64), np.array(ys, dtype=np.int64)

    ep_core, y_core = _build_episode_tensor(core_pids, n_shuffles=4)
    ep_all, y_all = _build_episode_tensor(probe_ids, n_shuffles=4)

    # Single-probe arrays for per-probe scale regularization
    single_data: List[Tuple[np.ndarray, np.ndarray]] = []
    for pid in probe_ids:
        mats = []
        ys = []
        for mi, m in enumerate(models):
            for vec in loo_lls[pid][m]:
                mats.append(vec)
                ys.append(mi)
        if mats:
            single_data.append((np.array(mats, dtype=np.float64), np.array(ys, dtype=np.int64)))
        else:
            single_data.append((np.zeros((0, K), dtype=np.float64), np.zeros((0,), dtype=np.int64)))

    def objective(w_vec: np.ndarray) -> float:
        w = np.clip(w_vec, WEIGHT_MIN, WEIGHT_MAX)
        loss = 0.0
        if len(y_core) > 0:
            loss += CALIBRATION_OBJECTIVE_WEIGHTS["core"] * _multi_probe_nll(w, ep_core, y_core)
        if len(y_all) > 0:
            loss += CALIBRATION_OBJECTIVE_WEIGHTS["all"] * _multi_probe_nll(w, ep_all, y_all)

        # Single-probe calibration anchor (0.15 total weight across probes)
        sp_losses = []
        for p_idx, (ll_mat, y_sp) in enumerate(single_data):
            if len(y_sp) == 0:
                continue
            scaled = ll_mat * w[p_idx]
            scaled -= np.max(scaled, axis=1, keepdims=True)
            log_z = np.log(np.sum(np.exp(scaled), axis=1))
            sp_losses.append(float(np.mean(-(scaled[np.arange(len(y_sp)), y_sp] - log_z))))
        if sp_losses:
            loss += CALIBRATION_OBJECTIVE_WEIGHTS["single"] * float(np.mean(sp_losses))

        # Mild L2 prior toward 1.0 for stability
        loss += CALIBRATION_OBJECTIVE_WEIGHTS["l2_prior"] * float(np.mean((w - 1.0) ** 2))
        return loss

    w_init = np.ones(P, dtype=np.float64)
    try:
        from scipy.optimize import minimize

        res = minimize(
            objective,
            w_init,
            method="L-BFGS-B",
            bounds=[(WEIGHT_MIN, WEIGHT_MAX)] * P,
            options={"maxiter": 200, "ftol": 1e-7},
        )
        w_best = np.clip(res.x, WEIGHT_MIN, WEIGHT_MAX)
    except Exception:
        # Pure-NumPy coordinate descent fallback
        w_best = w_init.copy()
        grid = np.linspace(WEIGHT_MIN, WEIGHT_MAX, 28)
        for _ in range(4):
            for p_idx in range(P):
                best_val = w_best[p_idx]
                best_loss = objective(w_best)
                for cand in grid:
                    w_try = w_best.copy()
                    w_try[p_idx] = cand
                    cand_loss = objective(w_try)
                    if cand_loss < best_loss:
                        best_loss = cand_loss
                        best_val = float(cand)
                w_best[p_idx] = best_val

    return {pid: round(float(w_best[i]), 4) for i, pid in enumerate(probe_ids)}


def main():
    parser = argparse.ArgumentParser(description="Learn StatLLM LOO-CV calibration weights & stability matrix.")
    parser.add_argument("--db-path", default="statllm.db", help="Path to SQLite database.")
    parser.add_argument("--output", default="statllm/stability_data.py", help="Output Python module path.")
    parser.add_argument("--no-db-cache", action="store_true", help="Do not write matrices into probe_matrices table.")
    args = parser.parse_args()

    db = Database(args.db_path)
    evaluator = LikelihoodEvaluator(db)
    probe_ids = list(ALL_PROBES.keys())

    print("Learning LOO-CV scalar calibration weights (w_p in [0.15, 1.50])...")
    calibration_weights = learn_calibration_weights(db, evaluator, probe_ids)
    for pid, w in calibration_weights.items():
        print(f"  {pid:16s}: w = {w:.4f}")

    stability_cache: Dict[str, Any] = {}
    for pid in probe_ids:
        m_res = get_probe_matrix(
            db,
            evaluator,
            pid,
            force_refresh=True,
            persist_cache=not args.no_db_cache,
        )
        matrix = m_res["matrix"]
        pair_p05: Dict[str, Dict[str, float]] = {}
        downside_list: List[float] = []

        for mA, row in matrix.items():
            pair_p05[mA] = {}
            for mB, pair in row.items():
                if mA == mB:
                    continue
                p05 = pair.get("quantiles", {}).get("p05", 0.0)
                pair_p05[mA][mB] = round(float(p05), 4)
                downside_list.append(max(0.0, -p05))

        avg_downside = sum(downside_list) / len(downside_list) if downside_list else 0.0
        global_stab = max(0.05, min(1.0, 1.0 - avg_downside))

        stability_cache[pid] = {
            "global_stability": round(float(global_stab), 4),
            "calibration_weight": calibration_weights.get(pid, 1.0),
            "pairwise_mdi_2class": m_res.get("pairwise_mdi_2class", 0.0),
            "pairwise_p05": pair_p05,
        }

    header = (
        '"""\n'
        "StatLLM Precomputed LOO-CV Probe Calibration Weights & Empirical Stability Matrix.\n"
        "Auto-generated from out-of-sample LOO-CV benchmarks.\n"
        '"""\n\n'
    )
    code = (
        header
        + "PROBE_CALIBRATION_WEIGHTS = "
        + pprint.pformat(calibration_weights, indent=2, width=120)
        + "\n\nPROBE_STABILITY_DATA = "
        + pprint.pformat(stability_cache, indent=2, width=120)
        + "\n"
    )

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(code)

    print(f"Saved {args.output} successfully!")


if __name__ == "__main__":
    main()
