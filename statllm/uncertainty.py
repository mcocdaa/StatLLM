"""
StatLLM Uncertainty Quantification: Probe-Stratified Submission-Level Block Bootstrap
& Finite-Reference Sample-Size Advisory.

Statistical Model & Honest Assumptions:
1. Within-array dependence: tokens and deterministic structural traits inside a single
   submitted array response are strongly correlated. Resampling therefore operates at
   the SUBMISSION (round/trial) block level:
   - When probes have repeated rounds (N_p >= 2), resampling is probe-stratified across
     whole submission blocks within each probe stratum (`bootstrap_unit = "stratified_submission_block"`),
     preserving both within-array correlation and the fixed multi-probe design.
   - When multiple probes are each submitted once (N_p = 1, N >= 2), resampling operates
     across whole submission blocks (`bootstrap_unit = "submission_block"`).
   - When only a single submission exists (N = 1, no between-round replication),
     resampling explicitly falls back to weighted decision-level resampling
     (`bootstrap_unit = "decision_single_round_fallback"`).
2. Empirical finite-reference variance floor (heuristic): finite reference-DB sample
   counts N_{ref,p,k} induce non-vanishing estimation variance modeled heuristically as
     sigma_ref^2(p, k) = REF_VAR_SCALE / max(REF_MIN_EFFECTIVE_SAMPLES, N_{ref,p,k})
   with calibrated constant REF_VAR_SCALE = 0.5.
3. Confidence intervals: both Independent Fitness and Closed-World Posteriors use
   empirical bootstrap percentiles [2.5%, 16%, 84%, 97.5%] (never parametric Student-t),
   with a finite-sample point-estimate containment hull so point estimates remain inside
   reported intervals under small-sample skewness.
"""

from collections import defaultdict
import hashlib
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from statllm.likelihood import (
    DEFAULT_BETA,
    DEFAULT_POSITIONAL_LAMBDA,
    FITNESS_SIGMOID_SCALE,
    log_likelihoods_to_posteriors,
    sigmoid,
)
from statllm.probes import ALL_PROBES

# Calibrated empirical heuristic for per-probe finite-reference DB variance floor
REF_VAR_SCALE = 0.5
_REF_VAR_SCALE = REF_VAR_SCALE
REF_MIN_EFFECTIVE_SAMPLES = 3.0
Z_95 = 1.96


def compute_confidence_intervals(
    parsed_records: List[Dict[str, Any]],
    matrix: Dict[str, Dict[str, Tuple[Dict[str, float], float]]],
    model_names: List[str],
    *,
    beta: float = DEFAULT_BETA,
    lam: float = DEFAULT_POSITIONAL_LAMBDA,
    n_boot: int = 800,
    model_decision_diffs: Optional[Dict[str, List[float]]] = None,
    model_decision_weights: Optional[Dict[str, List[float]]] = None,
    model_decision_lls: Optional[Dict[str, List[float]]] = None,
    dec_probe_ids: Optional[List[str]] = None,
    dec_sub_indices: Optional[List[int]] = None,
    independent_fitness: Optional[Dict[str, float]] = None,
    posteriors: Optional[Dict[str, float]] = None,
    scorer_fn: Optional[Callable[..., Tuple[float, List[float], List[float], List[float], List[float]]]] = None,
    precomp_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    precomp_cache: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
) -> Tuple[
    Dict[str, List[float]],
    Dict[str, List[float]],
    Dict[str, List[float]],
    Dict[str, List[float]],
    Dict[str, Any],
]:
    """
    Computes deterministically seeded vectorized B-replicate (default 800) Bootstrap
    68% and 95% Confidence Intervals for Independent Fitness and Closed-World Posteriors.
    """
    ci_fit_95: Dict[str, List[float]] = {}
    ci_fit_68: Dict[str, List[float]] = {}
    ci_post_95: Dict[str, List[float]] = {}
    ci_post_68: Dict[str, List[float]] = {}
    model_stats: Dict[str, Any] = {}

    if not model_names:
        return ci_fit_95, ci_fit_68, ci_post_95, ci_post_68, model_stats

    # Fallback: score parsed_records when precomputed per-decision arrays are omitted
    if (
        model_decision_diffs is None
        or model_decision_weights is None
        or model_decision_lls is None
        or dec_probe_ids is None
        or dec_sub_indices is None
    ):
        if scorer_fn is None:
            from statllm.likelihood import build_probe_precomp, score_record_detailed

            def _default_score(rec, cd, tot, l_val, pre):
                return score_record_detailed(rec, cd, tot, beta=beta, lam=l_val, precomp=pre)

            scorer_fn = _default_score
            if precomp_fn is None:
                def _default_precomp(cd, pid, cache, m):
                    return build_probe_precomp(cd, pid)

                precomp_fn = _default_precomp

        local_pre = precomp_cache if precomp_cache is not None else {}
        model_decision_diffs = {m: [] for m in model_names}
        model_decision_weights = {m: [] for m in model_names}
        model_decision_lls = {m: [] for m in model_names}
        dec_probe_ids = []
        dec_sub_indices = []
        for m_idx, m in enumerate(model_names):
            for s_idx, rec in enumerate(parsed_records):
                pid = rec["probe_id"]
                cd, raw_tot = matrix.get(m, {}).get(pid, ({}, 0.0))
                tot = raw_tot if raw_tot > 0.0 else 0.0
                pre = precomp_fn(cd, pid, local_pre, m) if (tot > 0.0 and precomp_fn is not None) else None
                _, d_lls, _, d_diffs, d_weights = scorer_fn(rec, cd, tot, lam, pre)
                model_decision_lls[m].extend(d_lls)
                model_decision_diffs[m].extend(d_diffs)
                model_decision_weights[m].extend(d_weights)
                if m_idx == 0:
                    dec_probe_ids.extend([pid] * len(d_weights))
                    dec_sub_indices.extend([s_idx] * len(d_weights))

    first_m = model_names[0]
    weights = np.asarray(model_decision_weights.get(first_m, []), dtype=np.float64)
    W = float(np.sum(weights)) if len(weights) > 0 else 0.0
    D = len(weights)
    K = len(model_names)
    B = max(1, int(n_boot))

    if W <= 0.0 or D == 0:
        for m in model_names:
            ci_fit_95[m] = [0.0, 1.0]
            ci_fit_68[m] = [0.0, 1.0]
            ci_post_95[m] = [0.0, 1.0]
            ci_post_68[m] = [0.0, 1.0]
            model_stats[m] = {
                "standard_error": 0.0,
                "obs_var": 0.0,
                "ref_var": 0.0,
                "mean_delta_ll": 0.0,
                "delta_ll": 0.0,
                "ref_samples": 0,
                "df": 0,
                "n_boot": B,
                "n_blocks": 0,
                "bootstrap_unit": "empty",
            }
        return ci_fit_95, ci_fit_68, ci_post_95, ci_post_68, model_stats

    # Assemble (D, K) decision matrices
    dec_diff_mat = np.column_stack([
        np.asarray(model_decision_diffs[m], dtype=np.float64) for m in model_names
    ])
    dec_ll_mat = np.column_stack([
        np.asarray(model_decision_lls[m], dtype=np.float64) for m in model_names
    ])

    obs_lls_vec = weights @ dec_ll_mat
    obs_mean_diffs = (weights @ dec_diff_mat) / W
    if posteriors is None:
        posteriors = log_likelihoods_to_posteriors({
            model_names[k]: float(obs_lls_vec[k]) for k in range(K)
        })
    if independent_fitness is None:
        independent_fitness = {
            model_names[k]: round(sigmoid(FITNESS_SIGMOID_SCALE * float(obs_mean_diffs[k])), 4)
            for k in range(K)
        }

    # Per-probe weight allocation and reference baseline effective sample sizes
    unique_probes = sorted(set(dec_probe_ids))
    P = len(unique_probes)
    probe_weights_vec = np.zeros(P, dtype=np.float64)
    for p_idx, pid in enumerate(unique_probes):
        probe_weights_vec[p_idx] = sum(
            float(weights[j]) for j in range(D) if dec_probe_ids[j] == pid
        )

    ref_counts_pk = np.zeros((P, K), dtype=np.float64)
    for p_idx, pid in enumerate(unique_probes):
        probe_obj = ALL_PROBES.get(pid)
        exp_l = probe_obj.expected_length if probe_obj is not None else 5
        for k_idx, m in enumerate(model_names):
            cd, t = matrix.get(m, {}).get(pid, ({}, 0.0))
            s_tot = cd.get("trait:has_dup_True", 0.0) + cd.get("trait:has_dup_False", 0.0)
            if s_tot <= 0.0 and pid == "arr_perm5":
                s_tot = sum(w for tok_k, w in cd.items() if tok_k.startswith("perm:") and w > 0.0)
            if s_tot <= 0.0:
                s_tot = t / max(1, exp_l)
            ref_counts_pk[p_idx, k_idx] = max(0.0, float(s_tot))

    # Empirical finite-reference variance floor per (probe, model)
    ref_var_pk = REF_VAR_SCALE / np.maximum(REF_MIN_EFFECTIVE_SAMPLES, ref_counts_pk)
    sigma_ref_pk = np.sqrt(ref_var_pk)
    probe_shares = probe_weights_vec / W
    ref_var_by_model = np.sum((probe_shares[:, None] ** 2) * ref_var_pk, axis=0)

    # Deterministic seed from input submissions so repeated evaluations are reproducible
    hasher = hashlib.blake2b(digest_size=8)
    for rec in parsed_records:
        hasher.update(str(rec.get("probe_id", "")).encode("utf-8"))
        hasher.update(b":")
        hasher.update(",".join(str(x) for x in rec.get("parsed_tokens", [])).encode("utf-8"))
        hasher.update(b"|")
    hasher.update(f"{B}:{lam:.4f}:{beta:.4f}:stratified_block_v2".encode("utf-8"))
    seed = int.from_bytes(hasher.digest(), "little")
    rng = np.random.default_rng(seed)

    # Group atomic decisions into submission-level blocks partitioned by probe_id
    sub_idx_arr = np.asarray(dec_sub_indices, dtype=np.int64)
    unique_blocks = sorted(set(int(s) for s in sub_idx_arr))
    blocks_by_probe: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in unique_blocks:
        mask = sub_idx_arr == s
        w_s = float(np.sum(weights[mask]))
        if w_s <= 0.0:
            continue
        first_pos = int(np.flatnonzero(mask)[0])
        pid = dec_probe_ids[first_pos]
        blocks_by_probe[pid].append({
            "mask": mask,
            "weight": w_s,
            "ll": weights[mask] @ dec_ll_mat[mask],
            "diff_sum": weights[mask] @ dec_diff_mat[mask],
        })

    multi_strata = {pid: blks for pid, blks in sorted(blocks_by_probe.items()) if len(blks) >= 2}
    singleton_blocks = [
        blks[0] for _pid, blks in sorted(blocks_by_probe.items()) if len(blks) == 1
    ]
    n_blocks = sum(len(blks) for blks in blocks_by_probe.values())

    ll_obs_boot = np.zeros((B, K), dtype=np.float64)
    diff_sum_obs_boot = np.zeros((B, K), dtype=np.float64)
    obs_var_vec = np.zeros(K, dtype=np.float64)
    df_total = 0

    def _resample_block_group(group_blocks: List[Dict[str, Any]]) -> None:
        nonlocal df_total
        m_blk = len(group_blocks)
        b_w = np.asarray([b["weight"] for b in group_blocks], dtype=np.float64)  # (m_blk,)
        b_ll = np.vstack([b["ll"] for b in group_blocks])                        # (m_blk, K)
        b_diff = np.vstack([b["diff_sum"] for b in group_blocks])                # (m_blk, K)
        W_grp = float(np.sum(b_w))

        p_blk = np.full(m_blk, 1.0 / float(m_blk), dtype=np.float64)
        mult_b = rng.multinomial(m_blk, p_blk, size=B).astype(np.float64)        # (B, m_blk)
        boot_W_grp = mult_b @ b_w                                                # (B,) strictly > 0
        scale = W_grp / boot_W_grp                                               # preserve stratum total weight

        ll_obs_boot[:] += (mult_b @ b_ll) * scale[:, None]
        diff_sum_obs_boot[:] += (mult_b @ b_diff) * scale[:, None]

        # Cluster-robust analytical variance contribution to overall mean bar_delta
        grp_mean = np.sum(b_diff, axis=0) / W_grp                                # (K,)
        blk_means = b_diff / b_w[:, None]                                        # (m_blk, K)
        w_shares_sq = (b_w / W) ** 2
        obs_var_vec[:] += (
            (float(m_blk) / float(m_blk - 1))
            * np.sum(w_shares_sq[:, None] * (blk_means - grp_mean[None, :]) ** 2, axis=0)
        )
        df_total += m_blk - 1

    def _resample_single_block_decisions(blk: Dict[str, Any]) -> None:
        nonlocal df_total
        mask = blk["mask"]
        w_b = weights[mask]
        W_b = float(np.sum(w_b))
        d_ll_b = dec_ll_mat[mask]
        d_diff_b = dec_diff_mat[mask]
        p_w = w_b / W_b
        w_sq_sum = float(np.sum(w_b ** 2))
        n_eff = max(1, int(round((W_b * W_b) / w_sq_sum))) if w_sq_sum > 0.0 else len(w_b)

        mult = rng.multinomial(n_eff, p_w, size=B).astype(np.float64)
        boot_w = mult * (W_b / float(n_eff))
        ll_obs_boot[:] += boot_w @ d_ll_b
        diff_sum_obs_boot[:] += boot_w @ d_diff_b

        blk_mean = (w_b @ d_diff_b) / W_b
        share_sq = (W_b / W) ** 2
        for k_idx in range(K):
            col = d_diff_b[:, k_idx]
            var_d = float(np.sum(w_b * (col - blk_mean[k_idx]) ** 2) / max(1.0, W_b - 1.0))
            obs_var_vec[k_idx] += share_sq * (var_d / max(1.0, float(n_eff)))
        df_total += max(1, int(round(n_eff - 1)))

    # 1. Resample every multi-round probe stratum as whole submission blocks
    for _pid, blks in multi_strata.items():
        _resample_block_group(blks)

    # 2. Resample singleton probes as whole submission blocks if >= 2, else single-round fallback
    if len(singleton_blocks) >= 2:
        _resample_block_group(singleton_blocks)
    elif len(singleton_blocks) == 1:
        _resample_single_block_decisions(singleton_blocks[0])

    if multi_strata:
        bootstrap_unit = "stratified_submission_block"
    elif n_blocks >= 2:
        bootstrap_unit = "submission_block"
    else:
        bootstrap_unit = "decision_single_round_fallback"

    mean_diff_obs_boot = diff_sum_obs_boot / W
    df = max(1, df_total)

    # Inject finite-reference estimation noise across probes & models
    eps_ref = rng.normal(0.0, 1.0, size=(B, P, K)) * sigma_ref_pk[None, :, :]
    ll_boot = ll_obs_boot + np.einsum("bpk,p->bk", eps_ref, probe_weights_vec)
    mean_diff_boot = mean_diff_obs_boot + np.einsum("bpk,p->bk", eps_ref, probe_shares)

    # Vectorized Log-Sum-Exp posterior simplex samples: (B, K)
    max_ll_boot = np.max(ll_boot, axis=1, keepdims=True)
    exp_ll_boot = np.exp(ll_boot - max_ll_boot)
    post_boot = exp_ll_boot / np.sum(exp_ll_boot, axis=1, keepdims=True)

    # Vectorized Sigmoid fitness samples: (B, K)
    fit_boot = 1.0 / (1.0 + np.exp(-np.clip(FITNESS_SIGMOID_SCALE * mean_diff_boot, -60.0, 60.0)))

    # Empirical bootstrap percentiles: [2.5, 16.0, 84.0, 97.5]
    fit_q = np.percentile(fit_boot, [2.5, 16.0, 84.0, 97.5], axis=0)
    post_q = np.percentile(post_boot, [2.5, 16.0, 84.0, 97.5], axis=0)

    for k_idx, m in enumerate(model_names):
        mean_d = float(obs_mean_diffs[k_idx])
        obs_var = float(max(0.0, obs_var_vec[k_idx]))
        ref_var = float(ref_var_by_model[k_idx])
        se = math.sqrt(obs_var + ref_var)
        avg_ref = float(np.mean(ref_counts_pk[:, k_idx])) if P > 0 else 0.0

        # Finite-sample point-estimate containment hull
        fit_pt = float(independent_fitness.get(m, round(sigmoid(FITNESS_SIGMOID_SCALE * mean_d), 4)))
        f68_lo = min(round(float(fit_q[1, k_idx]), 4), fit_pt)
        f68_hi = max(round(float(fit_q[2, k_idx]), 4), fit_pt)
        f95_lo = min(round(float(fit_q[0, k_idx]), 4), f68_lo)
        f95_hi = max(round(float(fit_q[3, k_idx]), 4), f68_hi)
        ci_fit_68[m] = [max(0.0, f68_lo), min(1.0, f68_hi)]
        ci_fit_95[m] = [max(0.0, f95_lo), min(1.0, f95_hi)]

        post_pt = float(posteriors.get(m, 0.0))
        p68_lo = min(round(float(post_q[1, k_idx]), 4), round(post_pt, 4))
        p68_hi = max(round(float(post_q[2, k_idx]), 4), round(post_pt, 4))
        p95_lo = min(round(float(post_q[0, k_idx]), 4), p68_lo)
        p95_hi = max(round(float(post_q[3, k_idx]), 4), p68_hi)
        ci_post_68[m] = [max(0.0, p68_lo), min(1.0, p68_hi)]
        ci_post_95[m] = [max(0.0, p95_lo), min(1.0, p95_hi)]

        model_stats[m] = {
            "standard_error": round(float(se), 4),
            "obs_var": round(float(obs_var), 6),
            "ref_var": round(float(ref_var), 6),
            "mean_delta_ll": round(float(mean_d), 4),
            "delta_ll": round(float(mean_d * W), 2),
            "ref_samples": int(round(avg_ref)),
            "df": df,
            "n_boot": B,
            "n_blocks": n_blocks,
            "bootstrap_unit": bootstrap_unit,
        }

    return ci_fit_95, ci_fit_68, ci_post_95, ci_post_68, model_stats


def compute_sample_advisory(
    n_samples: int,
    n_unique_probes: int,
    top_ci: List[float],
    top_raw_fit: float,
    top_model_stats: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Finite-reference-aware and Sigmoid-Jacobian corrected sample-size narrowing advisory.
    Uses normal-approximation span ratios (z=1.96) around observed mean_delta_ll with
    non-vanishing reference-DB variance floor `ref_var`.
    """
    ci_span = round(float(top_ci[1] - top_ci[0]), 4)
    is_low_sample = (n_samples <= 8) or (n_unique_probes < 5) or (ci_span >= 0.30)

    target_recom = max(15, n_samples * 3)
    obs_var_top = float(top_model_stats.get("obs_var", 0.0))
    ref_var_top = float(top_model_stats.get("ref_var", 0.0))
    mean_d_top = float(top_model_stats.get("mean_delta_ll", 0.0))
    sigmoid_jac = FITNESS_SIGMOID_SCALE * top_raw_fit * (1.0 - top_raw_fit)

    se_cur = math.sqrt(max(1e-12, obs_var_top + ref_var_top))
    se_proj = math.sqrt(max(1e-12, obs_var_top * (n_samples / float(target_recom)) + ref_var_top))
    se_floor = math.sqrt(max(0.0, ref_var_top))

    cur_sig_span = (
        sigmoid(FITNESS_SIGMOID_SCALE * (mean_d_top + Z_95 * se_cur))
        - sigmoid(FITNESS_SIGMOID_SCALE * (mean_d_top - Z_95 * se_cur))
    )
    proj_sig_span = (
        sigmoid(FITNESS_SIGMOID_SCALE * (mean_d_top + Z_95 * se_proj))
        - sigmoid(FITNESS_SIGMOID_SCALE * (mean_d_top - Z_95 * se_proj))
    )
    floor_sig_span = (
        sigmoid(FITNESS_SIGMOID_SCALE * (mean_d_top + Z_95 * se_floor))
        - sigmoid(FITNESS_SIGMOID_SCALE * (mean_d_top - Z_95 * se_floor))
    )

    if cur_sig_span > 1e-9 and ci_span > 0.0:
        shrink_ratio = min(1.0, max(0.0, proj_sig_span / cur_sig_span))
        expected_span = round(ci_span * shrink_ratio, 4)
        reduction_pct = round(max(0.0, min(95.0, (1.0 - shrink_ratio) * 100.0)), 1)
        ref_floor_span = round(ci_span * min(1.0, floor_sig_span / cur_sig_span), 4)
    else:
        expected_span = ci_span
        reduction_pct = 0.0
        ref_floor_span = ci_span

    return {
        "is_low_sample": is_low_sample,
        "sample_count": n_samples,
        "unique_probes": n_unique_probes,
        "ci_span": ci_span,
        "ci_span_pct": round(ci_span * 100, 1),
        "ci_radius_pct": round(ci_span * 50, 1),
        "recommended_samples": target_recom,
        "reduction_pct": reduction_pct,
        "expected_span_pct": round(expected_span * 100, 1),
        "expected_radius_pct": round(expected_span * 50, 1),
        "ref_floor_span_pct": round(ref_floor_span * 100, 1),
        "sigmoid_jacobian": round(float(sigmoid_jac), 4),
    }
