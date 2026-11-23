"""
StatLLM Inference Engine.

Performs:
1. Parsing of raw text into discrete arrays and structural traits.
2. Strictly normalized Dirichlet-Multinomial Joint Log-Likelihood computation
   (including exact 3-level chain-rule factorization for arr_int_big5,
   pure S_5 permutation modeling for arr_perm5, and strict CVC modeling for arr_pseudo_cvc5).
3. Multi-sample Maximum Likelihood, Posterior estimation, and LOO-CV calibrated
   scalar log-linear pooling (strictly transitive, zero Condorcet cycles).
4. Vectorized non-parametric + finite-reference Bootstrap 68% / 95% Confidence Intervals.
5. Open-world OOD assessment against both Uniform H0 and Empirical Pooled-LLM H_pop,
   plus exact finite-reference-aware CLT sample-size advisory.
"""

import hashlib
import math
from collections import defaultdict
from typing import Dict, Any, List, Tuple, Optional

import numpy as np

from statllm.probes import get_probe, PROBES, ALL_PROBES
from statllm.database import Database

try:
    from statllm.stability_data import PROBE_STABILITY_DATA
except ImportError:
    PROBE_STABILITY_DATA = {}

try:
    from statllm.stability_data import PROBE_CALIBRATION_WEIGHTS
except ImportError:
    PROBE_CALIBRATION_WEIGHTS = {}


CVC_CONSONANTS = "bcdfghjklmnpqrstvwxyz"
CVC_VOWELS = "aeiou"
_CVC_CONSONANT_SET = frozenset(CVC_CONSONANTS)
_CVC_VOWEL_SET = frozenset(CVC_VOWELS)

# Exact valid-domain cardinalities (independent of legacy +1/+2 INVALID padding in probes.py)
EXACT_PROBE_VOCAB_SIZES: Dict[str, int] = {
    "arr_int5": 100,
    "arr_color5": 7,
    "arr_rps5": 3,
    "arr_letter5": 26,
    "arr_perm5": 5,
    "arr_coin10": 2,
    "arr_dice6": 6,
    "arr_prime5": 25,
    "arr_bit8": 2,
    "arr_pseudo_cvc5": 2205,
    "arr_int_big5": 99000,
    "arr_grid_walk6": 4,
}

# Probes where has_duplicates is pigeonhole-constant (100% True) or domain-constant (0% True)
SKIP_HAS_DUP_PROBES = frozenset({
    "arr_rps5",
    "arr_bit8",
    "arr_grid_walk6",
    "arr_perm5",
    "arr_prime5",
})

# Exact-token Dirichlet smoothing inside each arr_int_big5 (len, prefix) fiber
BIG5_EXACT_BETA = 0.02

# Reference-DB finite-sample variance coefficient per probe
_REF_VAR_SCALE = 0.5


def _is_valid_cvc(tok: str) -> bool:
    return (
        len(tok) == 3
        and tok[0] in _CVC_CONSONANT_SET
        and tok[1] in _CVC_VOWEL_SET
        and tok[2] in _CVC_CONSONANT_SET
    )


def _is_valid_big5(tok: str) -> bool:
    return len(tok) in (4, 5) and tok.isdigit() and 1000 <= int(tok) <= 99999


def _exact_has_dup_null_prob(pid: str, v_size: int, exp_len: int) -> float:
    """Exact H0 probability P(has_duplicates=True) under uniform independent sampling."""
    if pid == "arr_coin10":
        # CoinArrayProbe defines has_duplicates = (max_streak >= 2); only HTHTHTHTHT and THTHTHTHTH lack streaks
        return 1022.0 / 1024.0
    if exp_len > v_size:
        return 1.0
    p_no_dup = 1.0
    for i in range(exp_len):
        p_no_dup *= (v_size - i) / float(v_size)
    return max(1e-12, min(1.0 - 1e-12, 1.0 - p_no_dup))


def _exact_is_sorted_null_prob(pid: str, v_size: int, exp_len: int) -> float:
    """Exact H0 probability P(is_sorted=True) under uniform sampling."""
    if pid == "arr_prime5":
        return 1.0 / 120.0
    if pid == "arr_int_big5":
        # BigIntArrayProbe checks ascending OR descending
        n_mono = 2 * math.comb(v_size + exp_len - 1, exp_len) - v_size
        return max(1e-12, min(1.0 - 1e-12, n_mono / float(v_size ** exp_len)))
    n_asc = math.comb(v_size + exp_len - 1, exp_len)
    return max(1e-12, min(1.0 - 1e-12, n_asc / float(v_size ** exp_len)))


def _exact_has_consec_null_prob(pid: str) -> float:
    """Exact H0 probability P(has_consecutive=True) under uniform independent sampling."""
    if pid == "arr_int5":
        return 0.1869
    if pid == "arr_int_big5":
        # 24 consecutive-digit integers in [1000, 99999] (6 asc + 7 desc 4-digit; 5 asc + 6 desc 5-digit)
        return 1.0 - (1.0 - 24.0 / 99000.0) ** 5
    return 0.5


def _build_probe_precomp(counts_dict: Dict[str, float], pid: str) -> Dict[str, Any]:
    """
    Single O(|counts_dict|) pass to pre-aggregate position totals, length/prefix/fiber totals,
    strict CVC totals, and permutation totals so per-token scoring is O(1).
    """
    pos_totals: Dict[int, float] = defaultdict(float)
    pre: Dict[str, Any] = {"pos_totals": pos_totals}

    if pid == "arr_int_big5":
        c_len4 = max(0.0, float(counts_dict.get("len:4", 0.0)))
        c_len5 = max(0.0, float(counts_dict.get("len:5", 0.0)))
        lpref_tot: Dict[int, float] = {4: 0.0, 5: 0.0}
        pos_lpref_tot: Dict[Tuple[int, int], float] = defaultdict(float)
        fiber_tot: Dict[Tuple[int, str], float] = defaultdict(float)
        pref_tot = 0.0
        pos_pref_tot: Dict[int, float] = defaultdict(float)

        for k, w in counts_dict.items():
            if w <= 0.0:
                continue
            if ":" not in k:
                if _is_valid_big5(k):
                    fiber_tot[(len(k), k[:2])] += w
            elif k.startswith("lpref:"):
                parts = k.split(":")
                if (
                    len(parts) == 3
                    and parts[1] in ("4", "5")
                    and len(parts[2]) == 2
                    and parts[2].isdigit()
                    and 10 <= int(parts[2]) <= 99
                ):
                    lpref_tot[int(parts[1])] += w
            elif k.startswith("pos_lpref:"):
                parts = k.split(":")
                if (
                    len(parts) == 4
                    and parts[1].isdigit()
                    and parts[2] in ("4", "5")
                    and len(parts[3]) == 2
                    and parts[3].isdigit()
                    and 10 <= int(parts[3]) <= 99
                ):
                    pos_lpref_tot[(int(parts[1]), int(parts[2]))] += w
            elif k.startswith("pref:"):
                p = k[5:]
                if len(p) == 2 and p.isdigit() and 10 <= int(p) <= 99:
                    pref_tot += w
            elif k.startswith("pos_pref:"):
                parts = k.split(":")
                if (
                    len(parts) == 3
                    and parts[1].isdigit()
                    and len(parts[2]) == 2
                    and parts[2].isdigit()
                    and 10 <= int(parts[2]) <= 99
                ):
                    pos_pref_tot[int(parts[1])] += w

        pre.update({
            "c_len4": c_len4,
            "c_len5": c_len5,
            "n_len": c_len4 + c_len5,
            "lpref_tot": lpref_tot,
            "pos_lpref_tot": pos_lpref_tot,
            "fiber_tot": fiber_tot,
            "pref_tot": pref_tot,
            "pos_pref_tot": pos_pref_tot,
        })
    elif pid == "arr_pseudo_cvc5":
        cvc_tot = 0.0
        cvc_pos_totals: Dict[int, float] = defaultdict(float)
        for k, w in counts_dict.items():
            if w <= 0.0:
                continue
            if ":" not in k:
                if _is_valid_cvc(k):
                    cvc_tot += w
            elif k.startswith("pos:"):
                parts = k.split(":", 2)
                if len(parts) == 3 and parts[1].isdigit() and _is_valid_cvc(parts[2]):
                    cvc_pos_totals[int(parts[1])] += w
        pre["cvc_tot"] = cvc_tot
        pre["cvc_pos_totals"] = cvc_pos_totals
        pre["tot_init"] = sum(max(0.0, counts_dict.get(f"init:{c}", 0.0)) for c in CVC_CONSONANTS)
        pre["tot_vow"] = sum(max(0.0, counts_dict.get(f"vow:{v}", 0.0)) for v in CVC_VOWELS)
        pre["tot_coda"] = sum(max(0.0, counts_dict.get(f"coda:{c}", 0.0)) for c in CVC_CONSONANTS)
    elif pid == "arr_perm5":
        n_perm = 0.0
        for k, w in counts_dict.items():
            if w <= 0.0:
                continue
            if k.startswith("perm:"):
                n_perm += w
            elif k.startswith("pos:"):
                parts = k.split(":", 2)
                if len(parts) == 3 and parts[1].isdigit():
                    pos_totals[int(parts[1])] += w
        pre["n_perm"] = n_perm
    else:
        for k, w in counts_dict.items():
            if w > 0.0 and k.startswith("pos:"):
                parts = k.split(":", 2)
                if len(parts) == 3 and parts[1].isdigit():
                    pos_totals[int(parts[1])] += w

    return pre


def _sigmoid(x: float) -> float:
    if x >= 60.0:
        return 1.0
    if x <= -60.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


class LikelihoodEvaluator:
    def __init__(
        self,
        db: Database,
        alpha: Optional[float] = None,
        beta: float = 0.25,
        positional_lambda: float = 0.5,
    ):
        """
        db: Database instance.
        alpha: Deprecated legacy parameter retained only for backward API compatibility.
        beta: Dirichlet-Multinomial symmetric prior pseudo-count (default 0.25).
              Guarantees strictly normalized probability distributions (sum P == 1.0)
              and Bernstein-von Mises asymptotic consistency as N -> infty.
        positional_lambda: Interpolation weight for position-specific distribution.
                           Range: [0.0, 1.0]. Default: 0.5.
        """
        _ = alpha  # Accepted for backward compatibility; Dirichlet smoothing uses beta.
        self.db = db
        self.beta = max(0.01, float(beta))
        self.positional_lambda = max(0.0, min(1.0, float(positional_lambda)))
        self._cached_matrix: Optional[Dict[str, Any]] = None
        self._cached_models: Optional[List[Dict[str, Any]]] = None
        self._cached_precomp: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._cached_matrix_sig: Any = None
        self._cached_models_sig: Any = None

    def _get_db_signature(self) -> Any:
        fn = getattr(self.db, "get_db_signature", None)
        if callable(fn):
            return fn()
        fn_priv = getattr(self.db, "_get_db_signature", None)
        if callable(fn_priv):
            return fn_priv()
        return None

    def get_token_prob(
        self,
        counts_dict: Dict[str, float],
        total_weight: float,
        val: str,
        vocab_size: int,
    ) -> float:
        """
        Calculates Bayesian Dirichlet-Multinomial predictive probability:
        P(token | probe, model) = (c + beta) / (total_weight + vocab_size * beta)
        Guarantees sum_{v in V} P(v) == 1.0 and pure uniform 1/V on zero-sample fallback.
        """
        v_size = max(1, vocab_size)
        if total_weight <= 0.0:
            return 1.0 / v_size

        c = counts_dict.get(val, 0.0)
        return (c + self.beta) / (total_weight + v_size * self.beta)

    def get_interpolated_token_prob(
        self,
        counts_dict: Dict[str, float],
        total_weight: float,
        val: str,
        pos_idx: int,
        vocab_size: int,
        expected_len: int,
        lam: float,
        pos_total: Optional[float] = None,
    ) -> float:
        """
        Calculates position-interpolated probability:
        P(token | pos, probe, model) = (1 - lam) * P_global(token) + lam * P_pos(token | pos)
        where both P_global and P_pos are strictly normalized Dirichlet-Multinomial distributions.
        Uses O(1) lookup when precomputed pos_total is provided.
        """
        p_global = self.get_token_prob(counts_dict, total_weight, val, vocab_size)
        if lam <= 0.0 or expected_len <= 0 or total_weight <= 0.0:
            return p_global

        v_size = max(1, vocab_size)
        pos_tok = f"pos:{pos_idx}:{val}"
        c_pos = counts_dict.get(pos_tok, 0.0)

        if pos_total is None:
            prefix = f"pos:{pos_idx}:"
            pos_total = sum(w for k, w in counts_dict.items() if w > 0.0 and k.startswith(prefix))

        if pos_total <= 0.0:
            # Strict conservation: if no positional counts exist at pos_idx, fall back to p_global
            p_pos = p_global
        else:
            p_pos = (c_pos + self.beta) / (pos_total + v_size * self.beta)

        if lam >= 1.0:
            return p_pos
        return (1.0 - lam) * p_global + lam * p_pos

    def clear_cache(self):
        self._cached_matrix = None
        self._cached_models = None
        self._cached_precomp = {}
        self._cached_matrix_sig = None
        self._cached_models_sig = None

    def _get_or_build_precomp(
        self,
        counts_dict: Dict[str, float],
        pid: str,
        cache: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        if cache is not None and model_name is not None:
            key = (model_name, pid)
            cached = cache.get(key)
            if cached is not None:
                return cached
            pre = _build_probe_precomp(counts_dict, pid)
            cache[key] = pre
            return pre
        return _build_probe_precomp(counts_dict, pid)

    def evaluate(
        self,
        submissions: List[Dict[str, str]],
        positional_lambda: Optional[float] = None,
        n_boot: int = 800,
        matrix: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates a set of user submissions containing array answers.
        """
        if not submissions:
            raise ValueError("No submissions provided for evaluation.")

        lam = self.positional_lambda if positional_lambda is None else positional_lambda
        lam = max(0.0, min(1.0, float(lam)))
        n_boot = max(1, int(n_boot)) if n_boot is not None else 800

        # 1. Parse all user submissions
        parsed = []
        validation_warnings = []
        for idx_sub, item in enumerate(submissions):
            pid = item.get("probe_id")
            raw = item.get("raw_text", "")
            probe = get_probe(pid)
            if not probe:
                raise ValueError(f"Unknown probe ID: {pid}")

            parse_res = probe.parse(raw)
            suggested_probe_id = None
            if not parse_res["is_valid"]:
                for alt_pid, alt_probe in ALL_PROBES.items():
                    if alt_pid != pid:
                        alt_res = alt_probe.parse(raw)
                        if alt_res.get("is_valid", False):
                            suggested_probe_id = alt_pid
                            break
                validation_warnings.append({
                    "submission_index": idx_sub,
                    "probe_id": pid,
                    "suggested_probe_id": suggested_probe_id,
                    "message": (
                        f"Input for probe '{pid}' could not be parsed into valid elements."
                        + (f" Detected match for probe '{suggested_probe_id}'." if suggested_probe_id else "")
                    ),
                })

            exact_v = EXACT_PROBE_VOCAB_SIZES.get(pid, max(1, probe.element_vocab_size))
            parsed.append({
                "probe_id": pid,
                "raw_text": raw,
                "parsed_tokens": parse_res["parsed_tokens"],
                "is_valid": parse_res["is_valid"],
                "strictly_complied": parse_res["strictly_complied"],
                "suggested_probe_id": suggested_probe_id,
                "traits": parse_res.get("traits", {}),
                "element_vocab_size": exact_v,
                "expected_length": probe.expected_length,
            })

        # Check for duplicate submissions across valid inputs
        seen_token_keys: Dict[Tuple[str, Tuple[str, ...]], List[int]] = {}
        for idx, rec in enumerate(parsed):
            rec["is_duplicate"] = False
            if rec["is_valid"] and rec["parsed_tokens"]:
                norm_tokens = tuple(str(x).strip().lower() for x in rec["parsed_tokens"])
                key = (rec["probe_id"], norm_tokens)
                if key in seen_token_keys:
                    rec["is_duplicate"] = True
                    seen_token_keys[key].append(idx)
                else:
                    seen_token_keys[key] = [idx]

        duplicate_warnings = []
        for (pid, tokens), indices in seen_token_keys.items():
            if len(indices) > 1:
                duplicate_warnings.append({
                    "probe_id": pid,
                    "indices": indices,
                    "rows": [i + 1 for i in indices],
                    "tokens": list(tokens),
                })

        # 2. Load count table from database (with in-memory cache synchronized with db signature)
        sig = self._get_db_signature()
        use_cached_precomp = False
        if matrix is None:
            if (
                self._cached_matrix is None
                or self._cached_matrix_sig != sig
            ):
                self._cached_matrix = self.db.get_all_model_probe_counts()
                self._cached_precomp = {}
                self._cached_matrix_sig = sig
            matrix = self._cached_matrix
            use_cached_precomp = True

        if (
            self._cached_models is None
            or self._cached_models_sig != sig
        ):
            self._cached_models = self.db.list_models()
            self._cached_models_sig = sig
        models = self._cached_models
        model_names = [m["name"] for m in models] if models else list(matrix.keys())

        if not model_names:
            raise ValueError("No baseline models found in database. Please seed the database first.")

        precomp_cache: Dict[Tuple[str, str], Dict[str, Any]] = self._cached_precomp if use_cached_precomp else {}

        # 3. Compute joint log-likelihood and per-decision diagnostics in a single pass
        log_likelihoods: Dict[str, float] = {}
        submission_lls: List[Dict[str, float]] = [{} for _ in parsed]
        model_decision_lls: Dict[str, List[float]] = {m: [] for m in model_names}
        model_decision_diffs: Dict[str, List[float]] = {m: [] for m in model_names}
        model_decision_weights: Dict[str, List[float]] = {m: [] for m in model_names}
        dec_probe_ids: List[str] = []
        dec_null_lls: List[float] = []

        # Track which models have actual baseline observations for each probe (for H_pop)
        probe_active_models: Dict[str, List[str]] = {}
        for rec in parsed:
            pid = rec["probe_id"]
            if pid not in probe_active_models:
                probe_active_models[pid] = [
                    mod for mod in model_names
                    if matrix.get(mod, {}).get(pid, ({}, 0.0))[1] > 0.0
                ]

        for m_idx, m in enumerate(model_names):
            ll = 0.0
            for s_idx, record in enumerate(parsed):
                pid = record["probe_id"]
                counts_dict, raw_tot = matrix.get(m, {}).get(pid, ({}, 0.0))
                # Pure uniform 1/V fallback when raw_tot <= 0.0 (never borrow max(tots))
                tot = raw_tot if raw_tot > 0.0 else 0.0
                pre = self._get_or_build_precomp(counts_dict, pid, precomp_cache, m) if tot > 0.0 else None
                rec_ll, d_lls, d_null_lls, d_diffs, d_weights = self._score_record_detailed(
                    record, counts_dict, tot, lam, precomp=pre
                )
                ll += rec_ll
                submission_lls[s_idx][m] = rec_ll
                model_decision_lls[m].extend(d_lls)
                model_decision_diffs[m].extend(d_diffs)
                model_decision_weights[m].extend(d_weights)
                if m_idx == 0:
                    dec_probe_ids.extend([pid] * len(d_weights))
                    dec_null_lls.extend(d_null_lls)

            log_likelihoods[m] = ll

        # 4. Compute independent fitness (unrounded + rounded)
        raw_fitness: Dict[str, float] = {}
        independent_fitness: Dict[str, float] = {}
        for m in model_names:
            diffs = np.array(model_decision_diffs[m], dtype=np.float64)
            weights = np.array(model_decision_weights[m], dtype=np.float64)
            W = float(np.sum(weights))
            mean_diff = float(np.sum(diffs * weights) / W) if W > 0.0 else 0.0
            fit = _sigmoid(2.5 * mean_diff)
            raw_fitness[m] = fit
            independent_fitness[m] = round(fit, 4)

        sample_m = model_names[0]
        weights_arr = np.array(model_decision_weights[sample_m], dtype=np.float64)
        d_factor = float(np.sum(weights_arr)) if len(weights_arr) > 0 else 1.0
        null_ll = float(np.dot(weights_arr, np.array(dec_null_lls, dtype=np.float64))) if len(weights_arr) > 0 else 0.0

        # 5. Closed-world posterior probabilities via Log-Sum-Exp
        posteriors = self._log_likelihoods_to_posteriors(log_likelihoods)

        # 6. Rank models by unrounded (log_likelihood, raw_fitness) — guarantees top_model == argmax(posteriors)
        ranked_models = sorted(
            model_names,
            key=lambda m: (log_likelihoods[m], raw_fitness[m]),
            reverse=True,
        )
        top_model = ranked_models[0]
        top_fit = independent_fitness[top_model]
        top_raw_fit = raw_fitness[top_model]
        second_fit = independent_fitness[ranked_models[1]] if len(ranked_models) > 1 else 0.0
        margin = top_fit - second_fit

        # 7. Vectorized Bootstrap 68% and 95% Confidence Intervals & model statistics
        (
            ci_fit_95,
            ci_fit_68,
            ci_post_95,
            ci_post_68,
            model_stats,
        ) = self._compute_confidence_intervals(
            parsed,
            matrix,
            model_names,
            lam=lam,
            n_boot=n_boot,
            model_decision_diffs=model_decision_diffs,
            model_decision_weights=model_decision_weights,
            model_decision_lls=model_decision_lls,
            dec_probe_ids=dec_probe_ids,
            independent_fitness=independent_fitness,
            posteriors=posteriors,
            precomp_cache=precomp_cache,
        )

        # 8. Open-World OOD Assessment (Pooled Empirical LLM Population Background H_pop)
        ood_assessment = self._compute_ood_assessment(
            top_model=top_model,
            top_raw_fit=top_raw_fit,
            top_ll=log_likelihoods[top_model],
            model_names=model_names,
            model_decision_lls=model_decision_lls,
            weights_arr=weights_arr,
            dec_probe_ids=dec_probe_ids,
            probe_active_models=probe_active_models,
            null_ll=null_ll,
        )

        entropy = -sum(p * math.log2(p) for p in posteriors.values() if p > 1e-9)

        summary_stats = {
            "total_decisions": round(d_factor, 1),
            "null_baseline_ll": round(null_ll, 2),
            "sample_count": len(parsed),
            "unique_probes": len(set(r["probe_id"] for r in parsed)),
            "entropy": round(entropy, 4),
            "margin": round(margin, 4),
        }

        for m in model_names:
            if m in model_stats:
                model_stats[m]["fitness"] = independent_fitness.get(m, 0.0)
                model_stats[m]["posterior"] = posteriors.get(m, 0.0)
                model_stats[m]["log_likelihood"] = round(log_likelihoods.get(m, 0.0), 2)
                model_stats[m]["ci_68"] = ci_fit_68.get(m, [0.0, 1.0])
                model_stats[m]["ci_95"] = ci_fit_95.get(m, [0.0, 1.0])
                model_stats[m]["ci_post_68"] = ci_post_68.get(m, [0.0, 1.0])
                model_stats[m]["ci_post_95"] = ci_post_95.get(m, [0.0, 1.0])

        # 9. Exact Finite-Reference & Sigmoid-Jacobian Sample Size Uncertainty Advisory
        top_ci = ci_fit_95.get(top_model, [0.0, 1.0])
        ci_span = round(float(top_ci[1] - top_ci[0]), 4)
        n_samples = len(parsed)
        n_unique_probes = len(set(r["probe_id"] for r in parsed))
        is_low_sample = (n_samples <= 8) or (n_unique_probes < 5) or (ci_span >= 0.30)

        target_recom = max(15, n_samples * 3)
        top_ms = model_stats.get(top_model, {})
        obs_var_top = float(top_ms.get("obs_var", 0.0))
        ref_var_top = float(top_ms.get("ref_var", 0.0))
        mean_d_top = float(top_ms.get("mean_delta_ll", 0.0))
        sigmoid_jac = 2.5 * top_raw_fit * (1.0 - top_raw_fit)

        se_cur = math.sqrt(max(1e-12, obs_var_top + ref_var_top))
        se_proj = math.sqrt(max(1e-12, obs_var_top * (n_samples / float(target_recom)) + ref_var_top))
        se_floor = math.sqrt(max(0.0, ref_var_top))

        z95 = 1.96
        cur_sig_span = _sigmoid(2.5 * (mean_d_top + z95 * se_cur)) - _sigmoid(2.5 * (mean_d_top - z95 * se_cur))
        proj_sig_span = _sigmoid(2.5 * (mean_d_top + z95 * se_proj)) - _sigmoid(2.5 * (mean_d_top - z95 * se_proj))
        floor_sig_span = _sigmoid(2.5 * (mean_d_top + z95 * se_floor)) - _sigmoid(2.5 * (mean_d_top - z95 * se_floor))

        if cur_sig_span > 1e-9 and ci_span > 0.0:
            shrink_ratio = min(1.0, max(0.0, proj_sig_span / cur_sig_span))
            expected_span = round(ci_span * shrink_ratio, 4)
            reduction_pct = round(max(0.0, min(95.0, (1.0 - shrink_ratio) * 100.0)), 1)
            ref_floor_span = round(ci_span * min(1.0, floor_sig_span / cur_sig_span), 4)
        else:
            expected_span = ci_span
            reduction_pct = 0.0
            ref_floor_span = ci_span

        sample_advisory = {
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

        # 10. LOO-CV Calibrated Scalar Log-Linear Pooling Robust Attribution
        robust_attribution = self.compute_robust_attribution(
            parsed_records=parsed,
            raw_posteriors=posteriors,
            matrix=matrix,
            model_names=model_names,
            lam=lam,
            submission_lls=submission_lls,
        )

        return {
            "parsed_submissions": parsed,
            "independent_fitness": independent_fitness,
            "posteriors": posteriors,
            "confidence_intervals": ci_fit_95,
            "confidence_intervals_95": ci_fit_95,
            "confidence_intervals_68": ci_fit_68,
            "confidence_intervals_posteriors": ci_post_95,
            "confidence_intervals_posteriors_68": ci_post_68,
            "log_likelihoods": log_likelihoods,
            "model_statistics": model_stats,
            "summary_statistics": summary_stats,
            "sample_advisory": sample_advisory,
            "ood_assessment": ood_assessment,
            "top_model": top_model,
            "top_fitness": round(top_fit, 4),
            "top_probability": round(posteriors.get(top_model, 0.0), 4),
            "margin": round(margin, 4),
            "entropy": round(entropy, 4),
            "positional_lambda": round(lam, 3),
            "sample_count": len(parsed),
            "unique_probes_tested": len(set(r["probe_id"] for r in parsed)),
            "has_invalid_submissions": len(validation_warnings) > 0,
            "validation_warnings": validation_warnings,
            "has_duplicate_submissions": len(duplicate_warnings) > 0,
            "duplicate_warnings": duplicate_warnings,
            "robust_attribution": robust_attribution,
        }

    def _compute_ood_assessment(
        self,
        top_model: str,
        top_raw_fit: float,
        top_ll: float,
        model_names: List[str],
        model_decision_lls: Dict[str, List[float]],
        weights_arr: np.ndarray,
        dec_probe_ids: List[str],
        probe_active_models: Dict[str, List[str]],
        null_ll: float,
    ) -> Dict[str, Any]:
        """
        Compares the query's match against the top model vs a pooled empirical LLM
        population distribution H_pop (equal mixture of all baseline models' predictive
        probabilities per probe), computed directly from the evaluated decision log-probs.
        """
        W = float(np.sum(weights_arr)) if len(weights_arr) > 0 else 1.0
        n_dec = len(weights_arr)

        if n_dec == 0 or len(model_names) == 0:
            return {
                "top_vs_null_fitness": round(float(top_raw_fit), 4),
                "top_vs_pop_ll_gain": 0.0,
                "mean_ll_gain_vs_pop": 0.0,
                "pop_specificity": 0.5,
                "is_ood_suspect": True,
                "ood_level": "ood_suspect",
                "ood_reason_en": "No valid statistical decisions were extracted from the submitted output.",
                "ood_reason_zh": "提交样本中未能提取到有效统计决策特征。",
            }

        # Build decision-level pooled population log-likelihood (equal mixture over active models per probe)
        pop_ll = 0.0
        max_active_models = 0
        for j in range(n_dec):
            pid = dec_probe_ids[j]
            active = probe_active_models.get(pid, [])
            if len(active) > max_active_models:
                max_active_models = len(active)
            if active:
                p_pop_j = sum(math.exp(model_decision_lls[m][j]) for m in active) / float(len(active))
                pop_ll += float(weights_arr[j]) * math.log(max(p_pop_j, 1e-12))
            else:
                # No baseline models have data for this probe: H_pop reduces to uniform H0
                pop_ll += float(weights_arr[j]) * (null_ll / W)

        pop_ll_gain = top_ll - pop_ll
        mean_diff_vs_pop = pop_ll_gain / W if W > 0.0 else 0.0
        pop_specificity = _sigmoid(2.5 * mean_diff_vs_pop)

        # Calibrated against live 13-model LOO vs LOMO-OOD vs Uniform-H0 benchmarks:
        # - Uniform H0: top_fit ~ 0.27 (AUROC=1.000 vs ID)
        # - LOMO OOD: pop_specificity median 0.525 vs ID median 0.743 (AUROC=0.881)
        if top_raw_fit < 0.55:
            ood_level = "ood_suspect"
            is_ood_suspect = True
            ood_reason_en = (
                f"Output does not meaningfully exceed the uniform random baseline H0 "
                f"(Fitness {top_raw_fit*100:.1f}% < 55%, specificity vs generic LLM {pop_specificity*100:.1f}%). "
                f"Input may be uniform random noise, corrupted, or from an unmodeled source."
            )
            ood_reason_zh = (
                f"样本表现未显著高于均匀随机零假设 H0（吻合度 {top_raw_fit*100:.1f}% < 55%，相对通用大模型背景特异度 {pop_specificity*100:.1f}%），"
                f"疑似随机噪声、异常截断输出或未收录模型。"
            )
        elif max_active_models >= 2 and pop_specificity < 0.53:
            ood_level = "ood_suspect"
            is_ood_suspect = True
            ood_reason_en = (
                f"Although output beats uniform noise (Fitness {top_raw_fit*100:.1f}%), [{top_model}] "
                f"barely outperforms the pooled generic-LLM background H_pop "
                f"(ΔLL = {pop_ll_gain:+.2f}, specificity {pop_specificity*100:.1f}% < 53%). "
                f"Strong indicator of an unlisted / out-of-distribution LLM."
            )
            ood_reason_zh = (
                f"尽管样本偏离均匀随机分布（吻合度 {top_raw_fit*100:.1f}%），但最高分模型 [{top_model}] 相对「通用大模型混合背景 H_pop」几乎无显著特异增益"
                f"（ΔLL = {pop_ll_gain:+.2f}，特异度 {pop_specificity*100:.1f}% < 53%），高度疑似底库未收录的未知模型（OOD）。"
            )
        elif top_raw_fit < 0.68 or (max_active_models >= 2 and pop_specificity < 0.60):
            ood_level = "ambiguous"
            is_ood_suspect = False
            ood_reason_en = (
                f"Moderate specificity for [{top_model}] over the generic-LLM background H_pop "
                f"(ΔLL = {pop_ll_gain:+.2f}, specificity {pop_specificity*100:.1f}%). "
                f"Submit additional probes or rounds to disambiguate an unlisted model vs a close baseline match."
            )
            ood_reason_zh = (
                f"[{top_model}] 相对通用大模型背景 H_pop 的特异区分度处于中等边界区间"
                f"（ΔLL = {pop_ll_gain:+.2f}，特异度 {pop_specificity*100:.1f}%），建议补充更多探针或轮次以排除未知模型干扰。"
            )
        else:
            ood_level = "in_distribution"
            is_ood_suspect = False
            ood_reason_en = (
                f"Strong in-distribution fingerprint match for [{top_model}] "
                f"(Fitness {top_raw_fit*100:.1f}%, specificity vs generic LLM H_pop {pop_specificity*100:.1f}%, ΔLL = {pop_ll_gain:+.2f})."
            )
            ood_reason_zh = (
                f"样本与底库模型 [{top_model}] 的固有统计指纹高度吻合"
                f"（吻合度 {top_raw_fit*100:.1f}%，相对通用大模型背景特异度 {pop_specificity*100:.1f}%，ΔLL = {pop_ll_gain:+.2f}）。"
            )

        return {
            "top_vs_null_fitness": round(float(top_raw_fit), 4),
            "top_vs_pop_ll_gain": round(float(pop_ll_gain), 4),
            "mean_ll_gain_vs_pop": round(float(mean_diff_vs_pop), 4),
            "pop_specificity": round(float(pop_specificity), 4),
            "is_ood_suspect": is_ood_suspect,
            "ood_level": ood_level,
            "ood_reason_en": ood_reason_en,
            "ood_reason_zh": ood_reason_zh,
        }

    def _score_record_detailed(
        self,
        record: Dict[str, Any],
        counts_dict: Dict[str, float],
        tot: float,
        lam: float = 0.5,
        precomp: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, List[float], List[float], List[float], List[float]]:
        """
        Single source of truth for scoring one parsed submission record against a model's
        probe profile with strict Kolmogorov probability conservation (sum_{x in V} P(x) = 1.0).
        Returns (record_ll, dec_lls, dec_null_lls, dec_diffs, dec_weights).
        """
        pid = record["probe_id"]
        tokens = record["parsed_tokens"]
        v_size = EXACT_PROBE_VOCAB_SIZES.get(pid, max(1, int(record.get("element_vocab_size", 1))))
        exp_len = int(record.get("expected_length", len(tokens)))
        traits = record.get("traits", {})

        if tot > 0.0 and precomp is None:
            precomp = _build_probe_precomp(counts_dict, pid)

        rec_ll = 0.0
        dec_lls: List[float] = []
        dec_null_lls: List[float] = []
        dec_diffs: List[float] = []
        dec_weights: List[float] = []

        # Special case 1: arr_perm5 — pure S_5 permutation distribution (|S_5| = 120)
        if pid == "arr_perm5":
            perm_val = traits.get("canonical_perm", "INVALID")
            if perm_val and perm_val != "INVALID":
                p_null = 1.0 / 120.0
                if tot <= 0.0 or precomp is None or precomp.get("n_perm", 0.0) <= 0.0:
                    p_perm = p_null
                else:
                    n_perm = precomp["n_perm"]
                    c_perm = counts_dict.get(f"perm:{perm_val}", 0.0)
                    p_perm = (c_perm + self.beta) / (n_perm + 120.0 * self.beta)
                ll_val = math.log(max(p_perm, 1e-12))
                nll_val = math.log(p_null)
                return ll_val, [ll_val], [nll_val], [ll_val - nll_val], [1.0]

        pos_totals = precomp["pos_totals"] if precomp is not None else {}

        for idx, tok in enumerate(tokens):
            tok_str = str(tok).strip().lower() if pid == "arr_pseudo_cvc5" else str(tok)

            if pid == "arr_int_big5":
                p_null = 1.0 / 99000.0
                if tot <= 0.0 or precomp is None or not _is_valid_big5(tok_str):
                    p = p_null
                else:
                    d = len(tok_str)
                    pref = tok_str[:2]
                    fiber_sz = 100.0 if d == 4 else 1000.0
                    n_len = precomp["n_len"]

                    if n_len > 0.0:
                        # Level 1: P(len = d)
                        c_d = precomp["c_len4"] if d == 4 else precomp["c_len5"]
                        p_len = (c_d + self.beta) / (n_len + 2.0 * self.beta)

                        # Level 2: P(pref | len = d), interpolated global + positional over 90 prefixes 10..99
                        lpref_denom = precomp["lpref_tot"][d]
                        if lpref_denom > 0.0:
                            c_lpref = counts_dict.get(f"lpref:{d}:{pref}", 0.0)
                            p_pref_glob = (c_lpref + self.beta) / (lpref_denom + 90.0 * self.beta)
                        else:
                            p_pref_glob = 1.0 / 90.0

                        pos_len_denom = precomp["pos_lpref_tot"].get((idx, d), 0.0)
                        if pos_len_denom > 0.0:
                            c_pos_lpref = counts_dict.get(f"pos_lpref:{idx}:{d}:{pref}", 0.0)
                            p_pref_pos = (c_pos_lpref + self.beta) / (pos_len_denom + 90.0 * self.beta)
                        else:
                            p_pref_pos = p_pref_glob
                        p_pref = (1.0 - lam) * p_pref_glob + lam * p_pref_pos
                    else:
                        # Pre-rebuild DB fallback preserving exact sum == 1.0 over [1000, 99999]
                        p_len = (9000.0 / 99000.0) if d == 4 else (90000.0 / 99000.0)
                        pref_denom = precomp["pref_tot"]
                        if pref_denom > 0.0:
                            c_pref = counts_dict.get(f"pref:{pref}", 0.0)
                            p_pref_glob = (c_pref + self.beta) / (pref_denom + 90.0 * self.beta)
                        else:
                            p_pref_glob = 1.0 / 90.0

                        pos_pref_denom = precomp["pos_pref_tot"].get(idx, 0.0)
                        if pos_pref_denom > 0.0:
                            c_pos_pref = counts_dict.get(f"pos_pref:{idx}:{pref}", 0.0)
                            p_pref_pos = (c_pos_pref + self.beta) / (pos_pref_denom + 90.0 * self.beta)
                        else:
                            p_pref_pos = p_pref_glob
                        p_pref = (1.0 - lam) * p_pref_glob + lam * p_pref_pos

                    # Level 3: P(x | len = d, pref) over exact fiber size F_d in {100, 1000}
                    # Using exact sum of primary token counts in fiber (d, pref) guarantees sum == 1.0
                    # both when lpref: keys are present and on pre-rebuild DBs.
                    fiber_denom = precomp["fiber_tot"].get((d, pref), 0.0)
                    c_exact = counts_dict.get(tok_str, 0.0)
                    p_exact = (c_exact + BIG5_EXACT_BETA) / (fiber_denom + fiber_sz * BIG5_EXACT_BETA)

                    p = p_len * p_pref * p_exact

            elif pid == "arr_pseudo_cvc5":
                p_null = 1.0 / 2205.0
                if tot <= 0.0 or precomp is None or not _is_valid_cvc(tok_str):
                    p = p_null
                else:
                    cvc_tot = precomp["cvc_tot"]
                    if cvc_tot > 0.0:
                        p_g = (counts_dict.get(tok_str, 0.0) + self.beta) / (cvc_tot + 2205.0 * self.beta)
                    else:
                        p_g = p_null
                    cvc_pt = precomp["cvc_pos_totals"].get(idx, 0.0)
                    if cvc_pt > 0.0:
                        p_p = (counts_dict.get(f"pos:{idx}:{tok_str}", 0.0) + self.beta) / (cvc_pt + 2205.0 * self.beta)
                    else:
                        p_p = p_g
                    p_exact = (1.0 - lam) * p_g + lam * p_p

                    tot_init = precomp["tot_init"]
                    tot_vow = precomp["tot_vow"]
                    tot_coda = precomp["tot_coda"]
                    p_init = (
                        (counts_dict.get(f"init:{tok_str[0]}", 0.0) + self.beta) / (tot_init + 21.0 * self.beta)
                        if tot_init > 0.0
                        else 1.0 / 21.0
                    )
                    p_vow = (
                        (counts_dict.get(f"vow:{tok_str[1]}", 0.0) + self.beta) / (tot_vow + 5.0 * self.beta)
                        if tot_vow > 0.0
                        else 1.0 / 5.0
                    )
                    p_coda = (
                        (counts_dict.get(f"coda:{tok_str[2]}", 0.0) + self.beta) / (tot_coda + 21.0 * self.beta)
                        if tot_coda > 0.0
                        else 1.0 / 21.0
                    )
                    p_cvc = p_init * p_vow * p_coda
                    p = 0.40 * p_exact + 0.60 * p_cvc

            else:
                p_null = 1.0 / v_size
                if tot <= 0.0:
                    p = p_null
                else:
                    p = self.get_interpolated_token_prob(
                        counts_dict,
                        tot,
                        tok_str,
                        idx,
                        v_size,
                        exp_len,
                        lam,
                        pos_total=pos_totals.get(idx, 0.0),
                    )

            tok_ll = math.log(max(p, 1e-12))
            null_tok_ll = math.log(max(p_null, 1e-12))
            rec_ll += tok_ll
            dec_lls.append(tok_ll)
            dec_null_lls.append(null_tok_ll)
            dec_diffs.append(tok_ll - null_tok_ll)
            dec_weights.append(1.0)

        # Non-degenerate structural traits with exact H0 baseline probabilities
        if "has_duplicates" in traits and pid not in SKIP_HAS_DUP_PROBES:
            val = bool(traits["has_duplicates"])
            p_true_null = _exact_has_dup_null_prob(pid, v_size, exp_len)
            p_null_trait = p_true_null if val else (1.0 - p_true_null)
            c_t = counts_dict.get("trait:has_dup_True", 0.0)
            c_f = counts_dict.get("trait:has_dup_False", 0.0)
            trait_tot = c_t + c_f
            if tot > 0.0 and trait_tot > 0.0:
                p_dup = ((c_t if val else c_f) + self.beta) / (trait_tot + 2.0 * self.beta)
            else:
                p_dup = p_null_trait
            t_ll = math.log(max(p_dup, 1e-12))
            t_nll = math.log(max(p_null_trait, 1e-12))
            w = 0.5
            rec_ll += w * t_ll
            dec_lls.append(t_ll)
            dec_null_lls.append(t_nll)
            dec_diffs.append(t_ll - t_nll)
            dec_weights.append(w)

        if "is_sorted" in traits:
            val = bool(traits["is_sorted"])
            p_true_null = _exact_is_sorted_null_prob(pid, v_size, exp_len)
            p_null_trait = p_true_null if val else (1.0 - p_true_null)
            c_t = counts_dict.get("trait:is_sorted_True", 0.0)
            c_f = counts_dict.get("trait:is_sorted_False", 0.0)
            trait_tot = c_t + c_f
            if tot > 0.0 and trait_tot > 0.0:
                p_sort = ((c_t if val else c_f) + self.beta) / (trait_tot + 2.0 * self.beta)
            else:
                p_sort = p_null_trait
            t_ll = math.log(max(p_sort, 1e-12))
            t_nll = math.log(max(p_null_trait, 1e-12))
            w = 0.25 if pid == "arr_prime5" else 0.5
            rec_ll += w * t_ll
            dec_lls.append(t_ll)
            dec_null_lls.append(t_nll)
            dec_diffs.append(t_ll - t_nll)
            dec_weights.append(w)

        if "has_consecutive" in traits and traits["has_consecutive"] is not None:
            val = bool(traits["has_consecutive"])
            p_true_null = _exact_has_consec_null_prob(pid)
            p_null_trait = p_true_null if val else (1.0 - p_true_null)
            c_t = counts_dict.get("trait:consec_True", 0.0)
            c_f = counts_dict.get("trait:consec_False", 0.0)
            trait_tot = c_t + c_f
            if tot > 0.0 and trait_tot > 0.0:
                p_consec = ((c_t if val else c_f) + self.beta) / (trait_tot + 2.0 * self.beta)
            else:
                p_consec = p_null_trait
            t_ll = math.log(max(p_consec, 1e-12))
            t_nll = math.log(max(p_null_trait, 1e-12))
            w = 0.5
            rec_ll += w * t_ll
            dec_lls.append(t_ll)
            dec_null_lls.append(t_nll)
            dec_diffs.append(t_ll - t_nll)
            dec_weights.append(w)

        return rec_ll, dec_lls, dec_null_lls, dec_diffs, dec_weights

    def _score_record_for_model(
        self,
        record: Dict[str, Any],
        counts_dict: Dict[str, float],
        tot: float,
        lam: float = 0.5,
        precomp: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, List[float], List[float]]:
        """
        Public/internal single-record scorer returning (record_ll, decision_diffs, decision_weights).
        """
        rec_ll, _, _, dec_diffs, dec_weights = self._score_record_detailed(
            record, counts_dict, tot, lam=lam, precomp=precomp
        )
        return rec_ll, dec_diffs, dec_weights

    def compute_robust_attribution(
        self,
        parsed_records: List[Dict[str, Any]],
        raw_posteriors: Dict[str, float],
        matrix: Dict[str, Dict[str, Tuple[Dict[str, float], float]]],
        model_names: List[str],
        lam: float = 0.5,
        submission_lls: Optional[List[Dict[str, float]]] = None,
    ) -> Dict[str, Any]:
        """
        Computes LOO-CV Calibrated Scalar Log-Linear Pooling Robust Attribution:
            LL_cal(m) = sum_{r in parsed} w_{probe(r)} * LL_r(m)
        Because weights w_p > 0 depend ONLY on probe p (never on model pairs),
        ranking is strictly transitive (zero Condorcet cycles possible) and
        delta_ll(m) = LL_cal(m) - LL_cal(m*) <= 0.0 holds unconditionally.
        """
        if not parsed_records or not raw_posteriors or not model_names:
            return {}

        sorted_raw = sorted(raw_posteriors.items(), key=lambda x: -x[1])
        top_raw_model, top_raw_prob = sorted_raw[0]

        if submission_lls is None:
            local_precomp: Dict[Tuple[str, str], Dict[str, Any]] = {}
            submission_lls = []
            for rec in parsed_records:
                pid = rec["probe_id"]
                sub_m_ll: Dict[str, float] = {}
                for m in model_names:
                    cd, raw_tot = matrix.get(m, {}).get(pid, ({}, 0.0))
                    tot = raw_tot if raw_tot > 0.0 else 0.0
                    pre = self._get_or_build_precomp(cd, pid, local_precomp, m) if tot > 0.0 else None
                    rec_ll, _, _ = self._score_record_for_model(rec, cd, tot, lam, precomp=pre)
                    sub_m_ll[m] = rec_ll
                submission_lls.append(sub_m_ll)

        # 1. Per-probe scalar calibration weights from LOO-CV (fallback 1.0 for unseen probes)
        probe_weights: Dict[str, float] = {}
        sub_weights: List[float] = []
        for rec in parsed_records:
            pid = rec["probe_id"]
            w_p = float(PROBE_CALIBRATION_WEIGHTS.get(pid, 1.0))
            w_p = max(0.05, min(5.0, w_p))
            probe_weights[pid] = round(w_p, 4)
            sub_weights.append(w_p)

        # 2. Strictly additive calibrated log-likelihoods
        calibrated_lls: Dict[str, float] = {}
        for m in model_names:
            calibrated_lls[m] = sum(
                sub_weights[s_idx] * submission_lls[s_idx][m]
                for s_idx in range(len(parsed_records))
            )

        # 3. Monotonic ranking & champion-anchored relative deltas (guaranteed <= 0.0)
        sorted_candidates = sorted(
            model_names,
            key=lambda m: (calibrated_lls[m], raw_posteriors.get(m, 0.0)),
            reverse=True,
        )
        robust_top_model = sorted_candidates[0]
        robust_runner_up = sorted_candidates[1] if len(sorted_candidates) > 1 else robust_top_model

        top_cal_ll = calibrated_lls[robust_top_model]
        rel_deltas = {m: calibrated_lls[m] - top_cal_ll for m in model_names}

        robust_post_raw = self._log_likelihoods_to_posteriors(calibrated_lls)
        robust_post = {m: round(float(robust_post_raw[m]), 4) for m in model_names}
        robust_top_prob = robust_post[robust_top_model]
        robust_runner_up_prob = robust_post.get(robust_runner_up, 0.0)
        margin_pct = round(max(0.0, float((robust_post_raw[robust_top_model] - robust_post_raw.get(robust_runner_up, 0.0)) * 100.0)), 1)

        is_flipped = (robust_top_model != top_raw_model)

        # 4. Multi-model monotonic breakdown
        model_breakdown = []
        for rank, m in enumerate(sorted_candidates, 1):
            probe_contribs = []
            for s_idx, rec in enumerate(parsed_records):
                pid = rec["probe_id"]
                w_p = round(float(sub_weights[s_idx]), 3)
                raw_d = submission_lls[s_idx][m] - submission_lls[s_idx][robust_top_model]
                stab_entry = PROBE_STABILITY_DATA.get(pid, {})
                pair_map = stab_entry.get("pairwise_p05", {})
                p05_ab = float(pair_map.get(robust_top_model, {}).get(m, 0.0))
                p05_ba = float(pair_map.get(m, {}).get(robust_top_model, 0.0))
                downside = max(0.0, -p05_ab, -p05_ba)
                probe_contribs.append({
                    "submission_index": s_idx,
                    "probe_id": pid,
                    "raw_delta_ll": round(float(raw_d), 3),
                    "delta": round(float(raw_d), 3),
                    "pairwise_weight": w_p,
                    "w": w_p,
                    "weighted_delta": round(float(w_p * raw_d), 3),
                    "downside_tail_pct": round(float(downside * 100.0), 1),
                })

            delta_val = min(0.0, round(float(rel_deltas[m]), 3))
            if rank == 1:
                delta_val = 0.0
            model_breakdown.append({
                "rank": rank,
                "model": m,
                "model_name": m,
                "delta_ll": delta_val,
                "delta_log_likelihood": delta_val,
                "net_potential": round(float(rel_deltas[m]), 2),
                "posterior": robust_post[m],
                "probability": robust_post[m],
                "probe_contributions": probe_contribs,
                "probe_deltas": probe_contribs,
            })

        # 5. Per-probe head-to-head breakdown (champion vs runner-up)
        probe_breakdown = []
        pull_for_runner_up = []
        support_for_top = []
        for s_idx, rec in enumerate(parsed_records):
            pid = rec["probe_id"]
            w_p = round(float(sub_weights[s_idx]), 3)
            stab_entry = PROBE_STABILITY_DATA.get(pid, {})
            g_stab = float(stab_entry.get("global_stability", 0.85))
            pair_map = stab_entry.get("pairwise_p05", {})
            p05_ab = float(pair_map.get(robust_top_model, {}).get(robust_runner_up, 0.0))
            p05_ba = float(pair_map.get(robust_runner_up, {}).get(robust_top_model, 0.0))
            downside = max(0.0, -p05_ab, -p05_ba)
            c_stab = max(0.10, min(1.0, 1.0 - downside))

            tier = "High" if w_p >= 0.75 else ("Moderate" if w_p >= 0.45 else "Volatile")
            ll_top = submission_lls[s_idx].get(robust_top_model, 0.0)
            ll_run = submission_lls[s_idx].get(robust_runner_up, 0.0)
            delta_ll = round(float(ll_top - ll_run), 3)
            weighted_delta = round(float(w_p * (ll_top - ll_run)), 3)

            pb_item = {
                "submission_index": s_idx,
                "probe_id": pid,
                "global_stability_pct": round(g_stab * 100.0, 1),
                "contestant_stability_pct": round(c_stab * 100.0, 1),
                "downside_tail_pct": round(float(downside * 100.0), 1),
                "calibration_weight": w_p,
                "effective_weight": w_p,
                "stability_tier": tier,
                "is_volatile": w_p < 0.45,
                "favored_model": robust_top_model if delta_ll >= 0 else robust_runner_up,
                "delta_ll": delta_ll,
                "weighted_delta_ll": weighted_delta,
            }
            probe_breakdown.append(pb_item)

            diag_item = {
                "submission_index": s_idx,
                "probe_id": pid,
                "delta_ll": delta_ll,
                "weighted_delta_ll": weighted_delta,
                "effective_weight": w_p,
            }
            if delta_ll < 0:
                pull_for_runner_up.append(diag_item)
            else:
                support_for_top.append(diag_item)

        if pull_for_runner_up:
            pull_str = ", ".join(f"#{p['submission_index']+1} ({p['probe_id']})" for p in pull_for_runner_up)
            zh_comp = (
                f"次优模型 [{robust_runner_up}] 在题目 [{pull_str}] 存在局部似然领先，"
                f"经留一交叉验证（LOO-CV）探针校准权重汇聚后，整体仍落后于 [{robust_top_model}]。"
            )
            en_comp = (
                f"Runner-up [{robust_runner_up}] showed local likelihood support on probe(s) [{pull_str}], "
                f"but after LOO-CV scalar log-linear calibration [{robust_top_model}] remained ahead."
            )
        else:
            zh_comp = f"在测试的所有题目中，当前样本均一致偏向 [{robust_top_model}]，次优模型 [{robust_runner_up}] 未出现优势反向题。"
            en_comp = f"Across all evaluated probes, empirical evidence consistently favored [{robust_top_model}] over [{robust_runner_up}]."

        if support_for_top:
            anchor = max(support_for_top, key=lambda x: x["weighted_delta_ll"])
            zh_anchor = (
                f" 核心支撑题为 #{anchor['submission_index']+1} ({anchor['probe_id']})（校准后优势 ΔLL = +{anchor['weighted_delta_ll']:.2f}，"
                f"LOO-CV 校准权重 w = {anchor['effective_weight']:.3f}），为 [{robust_top_model}] 锁定稳健优势。"
            )
            en_anchor = (
                f" Decisive support came from probe #{anchor['submission_index']+1} ({anchor['probe_id']}) "
                f"(calibrated ΔLL = +{anchor['weighted_delta_ll']:.2f}, LOO-CV weight w = {anchor['effective_weight']:.3f}), "
                f"anchoring [{robust_top_model}]."
            )
        else:
            zh_anchor = ""
            en_anchor = ""

        competitive_diagnostic = {
            "top_model": robust_top_model,
            "runner_up_model": robust_runner_up,
            "top_probability": robust_top_prob,
            "runner_up_probability": robust_runner_up_prob,
            "margin_pct": margin_pct,
            "pull_probes_for_runner_up": [p["probe_id"] for p in pull_for_runner_up],
            "support_probes_for_top": [p["probe_id"] for p in support_for_top],
            "diagnostic_zh": f"{zh_comp}{zh_anchor}".strip(),
            "diagnostic_en": f"{en_comp}{en_anchor}".strip(),
        }

        if is_flipped:
            explanation_zh = (
                f"等权最大似然推断判定为 [{top_raw_model}] ({top_raw_prob*100:.1f}%)。"
                f"经 LOO-CV 标量对数线性校准（消除高方差探针的过度置信缩放）后，"
                f"稳健归属修正为 [{robust_top_model}] ({robust_top_prob*100:.1f}%)，且保证严格传递性与非正相对对数似然差。"
            )
            explanation_en = (
                f"Equal-weight MLE favored [{top_raw_model}] ({top_raw_prob*100:.1f}%). "
                f"After LOO-CV scalar log-linear calibration (correcting per-probe sharpness/overconfidence), "
                f"the strictly transitive robust attribution selected [{robust_top_model}] ({robust_top_prob*100:.1f}%)."
            )
        else:
            explanation_zh = competitive_diagnostic["diagnostic_zh"]
            explanation_en = competitive_diagnostic["diagnostic_en"]

        return {
            "top_model": robust_top_model,
            "top_probability": robust_top_prob,
            "runner_up_model": robust_runner_up,
            "runner_up_probability": robust_runner_up_prob,
            "margin_pct": margin_pct,
            "is_verdict_flipped": is_flipped,
            "raw_top_model": top_raw_model,
            "raw_top_probability": round(float(top_raw_prob), 4),
            "raw_posteriors": {m: round(float(p), 4) for m, p in raw_posteriors.items()},
            "posteriors": robust_post,
            "probe_weights": probe_weights,
            "calibration_method": "loo_cv_log_linear_pooling",
            "model_breakdown": model_breakdown,
            "probe_breakdown": probe_breakdown,
            "competitive_diagnostic": competitive_diagnostic,
            "explanation_zh": explanation_zh,
            "explanation_en": explanation_en,
        }

    def _log_likelihoods_to_posteriors(self, log_likelihoods: Dict[str, float]) -> Dict[str, float]:
        if not log_likelihoods:
            return {}
        max_ll = max(log_likelihoods.values())
        exps = {m: math.exp(ll - max_ll) for m, ll in log_likelihoods.items()}
        sum_exp = sum(exps.values())
        return {m: exps[m] / sum_exp for m in log_likelihoods}

    def _compute_confidence_intervals(
        self,
        parsed_records: List[Dict[str, Any]],
        matrix: Dict[str, Dict[str, Tuple[Dict[str, float], float]]],
        model_names: List[str],
        lam: float = 0.5,
        n_boot: int = 800,
        model_decision_diffs: Optional[Dict[str, List[float]]] = None,
        model_decision_weights: Optional[Dict[str, List[float]]] = None,
        model_decision_lls: Optional[Dict[str, List[float]]] = None,
        dec_probe_ids: Optional[List[str]] = None,
        independent_fitness: Optional[Dict[str, float]] = None,
        posteriors: Optional[Dict[str, float]] = None,
        precomp_cache: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
    ) -> Tuple[
        Dict[str, List[float]],
        Dict[str, List[float]],
        Dict[str, List[float]],
        Dict[str, List[float]],
        Dict[str, Any],
    ]:
        """
        Computes vectorized non-parametric + finite-reference Bootstrap 68% and 95%
        Confidence Intervals for both Independent Fitness and Closed-World Posteriors.

        Guarantees:
        - Uses actual vectorized n_boot resampling (default 800) on the posterior simplex;
        - Accounts for both user-sample observation variance and per-probe finite reference-DB variance;
        - Strictly contains point estimates (ci_95[0] <= ci_68[0] <= point <= ci_68[1] <= ci_95[1]);
        - Deterministic for identical submissions (seeded from input fingerprint).
        """
        ci_fit_95: Dict[str, List[float]] = {}
        ci_fit_68: Dict[str, List[float]] = {}
        ci_post_95: Dict[str, List[float]] = {}
        ci_post_68: Dict[str, List[float]] = {}
        model_stats: Dict[str, Any] = {}

        if not model_names:
            return ci_fit_95, ci_fit_68, ci_post_95, ci_post_68, model_stats

        # Fallback: if called directly without precomputed per-decision arrays, score via single source of truth
        if (
            model_decision_diffs is None
            or model_decision_weights is None
            or model_decision_lls is None
            or dec_probe_ids is None
        ):
            local_pre = precomp_cache if precomp_cache is not None else {}
            model_decision_diffs = {m: [] for m in model_names}
            model_decision_weights = {m: [] for m in model_names}
            model_decision_lls = {m: [] for m in model_names}
            dec_probe_ids = []
            for m_idx, m in enumerate(model_names):
                for rec in parsed_records:
                    pid = rec["probe_id"]
                    cd, raw_tot = matrix.get(m, {}).get(pid, ({}, 0.0))
                    tot = raw_tot if raw_tot > 0.0 else 0.0
                    pre = self._get_or_build_precomp(cd, pid, local_pre, m) if tot > 0.0 else None
                    _, d_lls, _, d_diffs, d_weights = self._score_record_detailed(rec, cd, tot, lam, precomp=pre)
                    model_decision_lls[m].extend(d_lls)
                    model_decision_diffs[m].extend(d_diffs)
                    model_decision_weights[m].extend(d_weights)
                    if m_idx == 0:
                        dec_probe_ids.extend([pid] * len(d_weights))

        first_m = model_names[0]
        weights = np.array(model_decision_weights.get(first_m, []), dtype=np.float64)
        W = float(np.sum(weights)) if len(weights) > 0 else 0.0
        D = len(weights)
        K = len(model_names)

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
                    "n_boot": int(max(1, n_boot)),
                }
            return ci_fit_95, ci_fit_68, ci_post_95, ci_post_68, model_stats

        # Assemble (D, K) decision matrices
        dec_diff_mat = np.column_stack([
            np.array(model_decision_diffs[m], dtype=np.float64) for m in model_names
        ])
        dec_ll_mat = np.column_stack([
            np.array(model_decision_lls[m], dtype=np.float64) for m in model_names
        ])

        # Compute exact observed point estimates if not passed
        obs_lls_vec = weights @ dec_ll_mat  # (K,)
        obs_mean_diffs = (weights @ dec_diff_mat) / W  # (K,)
        if posteriors is None:
            posteriors = self._log_likelihoods_to_posteriors({
                model_names[k]: float(obs_lls_vec[k]) for k in range(K)
            })
        if independent_fitness is None:
            independent_fitness = {
                model_names[k]: round(_sigmoid(2.5 * float(obs_mean_diffs[k])), 4) for k in range(K)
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

        # Per-probe reference estimation std on mean delta-LL: sqrt(_REF_VAR_SCALE / max(3, N_ref))
        ref_var_pk = _REF_VAR_SCALE / np.maximum(3.0, ref_counts_pk)  # (P, K)
        sigma_ref_pk = np.sqrt(ref_var_pk)
        probe_shares = probe_weights_vec / W  # (P,)
        ref_var_by_model = np.sum((probe_shares[:, None] ** 2) * ref_var_pk, axis=0)  # (K,)

        # Deterministic seed from input submissions so repeated evaluations are reproducible
        hasher = hashlib.blake2b(digest_size=8)
        for rec in parsed_records:
            hasher.update(str(rec.get("probe_id", "")).encode("utf-8"))
            hasher.update(b":")
            hasher.update(",".join(str(x) for x in rec.get("parsed_tokens", [])).encode("utf-8"))
            hasher.update(b"|")
        hasher.update(f"{n_boot}:{lam:.4f}:{self.beta:.4f}".encode("utf-8"))
        seed = int.from_bytes(hasher.digest(), "little")
        rng = np.random.default_rng(seed)

        B = max(1, int(n_boot))
        p_w = weights / W
        w_sq_sum = float(np.sum(weights ** 2))
        n_eff = max(1, int(round((W * W) / w_sq_sum))) if w_sq_sum > 0.0 else D

        # Paired multinomial bootstrap across the D decisions (preserves cross-model covariance)
        mult = rng.multinomial(n_eff, p_w, size=B).astype(np.float64)  # (B, D)
        boot_w = mult * (W / float(n_eff))  # Row sum == W exact

        ll_obs_boot = boot_w @ dec_ll_mat  # (B, K)
        mean_diff_obs_boot = (boot_w @ dec_diff_mat) / W  # (B, K)

        # Finite-reference estimation noise across probes & models
        eps_ref = rng.normal(0.0, 1.0, size=(B, P, K)) * sigma_ref_pk[None, :, :]
        ll_boot = ll_obs_boot + np.einsum("bpk,p->bk", eps_ref, probe_weights_vec)
        mean_diff_boot = mean_diff_obs_boot + np.einsum("bpk,p->bk", eps_ref, probe_shares)

        # Vectorized Log-Sum-Exp posterior simplex samples: (B, K)
        max_ll_boot = np.max(ll_boot, axis=1, keepdims=True)
        exp_ll_boot = np.exp(ll_boot - max_ll_boot)
        post_boot = exp_ll_boot / np.sum(exp_ll_boot, axis=1, keepdims=True)

        # Vectorized Sigmoid fitness samples: (B, K)
        fit_boot = 1.0 / (1.0 + np.exp(-np.clip(2.5 * mean_diff_boot, -60.0, 60.0)))

        # Exact bootstrap percentiles: [2.5, 16.0, 84.0, 97.5]
        fit_q = np.percentile(fit_boot, [2.5, 16.0, 84.0, 97.5], axis=0)   # (4, K)
        post_q = np.percentile(post_boot, [2.5, 16.0, 84.0, 97.5], axis=0) # (4, K)

        # Analytical observation variance of weighted mean (for exact sample_advisory & model_stats)
        df = max(2, int(round(n_eff - 1)))
        for k_idx, m in enumerate(model_names):
            mean_d = float(obs_mean_diffs[k_idx])
            col_diffs = dec_diff_mat[:, k_idx]
            var_d = float(np.sum(weights * (col_diffs - mean_d) ** 2) / max(1.0, W - 1.0))
            obs_var = var_d / max(1.0, float(n_eff))
            ref_var = float(ref_var_by_model[k_idx])
            se = math.sqrt(obs_var + ref_var)
            avg_ref = float(np.mean(ref_counts_pk[:, k_idx])) if P > 0 else 0.0

            fit_pt = float(independent_fitness.get(m, round(_sigmoid(2.5 * mean_d), 4)))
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
            }

        return ci_fit_95, ci_fit_68, ci_post_95, ci_post_68, model_stats
