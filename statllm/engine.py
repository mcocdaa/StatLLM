"""
StatLLM Inference Engine Facade.

Coordinates:
1. Input parsing and duplicate/mismatch diagnostics (`statllm.probes`).
2. Single-probe likelihood algebra & exact analytical H0 combinatorics (`statllm.likelihood`).
3. LOO-CV calibrated scalar log-linear pooling & H_pop OOD specificity (`statllm.pooling`).
4. Submission-level block bootstrap CIs & finite-reference sample advisory (`statllm.uncertainty`).

Re-exports core scoring symbols for full backwards compatibility with callers and tests.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from statllm.database import Database
from statllm.likelihood import (
    BIG5_EXACT_BETA,
    CVC_CONSONANTS,
    CVC_VOWELS,
    DEFAULT_BETA,
    DEFAULT_POSITIONAL_LAMBDA,
    EXACT_PROBE_VOCAB_SIZES,
    FITNESS_SIGMOID_SCALE,
    SKIP_HAS_DUP_PROBES,
    _build_probe_precomp,
    _exact_has_consec_null_prob,
    _exact_has_dup_null_prob,
    _exact_is_sorted_null_prob,
    _is_valid_big5,
    _is_valid_cvc,
    _sigmoid,
    build_probe_precomp,
    compute_independent_fitness,
    exact_has_consecutive_int_prob,
    get_interpolated_token_prob,
    get_token_prob,
    log_likelihoods_to_posteriors,
    score_record,
    score_record_detailed,
    sigmoid,
    stirling_second_kind,
)
from statllm.pooling import (
    CALIBRATION_OBJECTIVE_WEIGHTS,
    CALIBRATION_WEIGHT_MAX,
    CALIBRATION_WEIGHT_MIN,
    compute_ood_assessment,
    compute_robust_attribution,
)
from statllm.probes import ALL_PROBES, PROBES, get_probe
from statllm.uncertainty import (
    REF_VAR_SCALE,
    _REF_VAR_SCALE,
    compute_confidence_intervals,
    compute_sample_advisory,
)

try:
    from statllm.stability_data import PROBE_STABILITY_DATA
except ImportError:
    PROBE_STABILITY_DATA = {}

try:
    from statllm.stability_data import PROBE_CALIBRATION_WEIGHTS
except ImportError:
    PROBE_CALIBRATION_WEIGHTS = {}


__all__ = [
    "LikelihoodEvaluator",
    "DEFAULT_BETA",
    "DEFAULT_POSITIONAL_LAMBDA",
    "FITNESS_SIGMOID_SCALE",
    "BIG5_EXACT_BETA",
    "CALIBRATION_WEIGHT_MIN",
    "CALIBRATION_WEIGHT_MAX",
    "CALIBRATION_OBJECTIVE_WEIGHTS",
    "REF_VAR_SCALE",
    "_REF_VAR_SCALE",
    "CVC_CONSONANTS",
    "CVC_VOWELS",
    "EXACT_PROBE_VOCAB_SIZES",
    "SKIP_HAS_DUP_PROBES",
    "_is_valid_cvc",
    "_is_valid_big5",
    "_exact_has_dup_null_prob",
    "_exact_is_sorted_null_prob",
    "_exact_has_consec_null_prob",
    "exact_has_consecutive_int_prob",
    "stirling_second_kind",
    "build_probe_precomp",
    "_build_probe_precomp",
    "sigmoid",
    "_sigmoid",
    "PROBES",
    "ALL_PROBES",
]


class LikelihoodEvaluator:
    def __init__(
        self,
        db: Database,
        alpha: Optional[float] = None,
        beta: float = DEFAULT_BETA,
        positional_lambda: float = DEFAULT_POSITIONAL_LAMBDA,
    ):
        """
        db: Database instance.
        alpha: Deprecated legacy parameter retained only for backward API compatibility.
        beta: Dirichlet-Multinomial symmetric prior pseudo-count (default 0.25).
        positional_lambda: Jelinek-Mercer positional interpolation weight in [0.0, 1.0].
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
        return get_token_prob(counts_dict, total_weight, val, vocab_size, beta=self.beta)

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
        return get_interpolated_token_prob(
            counts_dict,
            total_weight,
            val,
            pos_idx,
            vocab_size,
            expected_len,
            lam,
            beta=self.beta,
            pos_total=pos_total,
        )

    def clear_cache(self) -> None:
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
            pre = build_probe_precomp(counts_dict, pid)
            cache[key] = pre
            return pre
        return build_probe_precomp(counts_dict, pid)

    def _score_record_detailed(
        self,
        record: Dict[str, Any],
        counts_dict: Dict[str, float],
        tot: float,
        lam: float = DEFAULT_POSITIONAL_LAMBDA,
        precomp: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, List[float], List[float], List[float], List[float]]:
        return score_record_detailed(
            record, counts_dict, tot, beta=self.beta, lam=lam, precomp=precomp
        )

    def _score_record_for_model(
        self,
        record: Dict[str, Any],
        counts_dict: Dict[str, float],
        tot: float,
        lam: float = DEFAULT_POSITIONAL_LAMBDA,
        precomp: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, List[float], List[float]]:
        return score_record(
            record, counts_dict, tot, beta=self.beta, lam=lam, precomp=precomp
        )

    def _log_likelihoods_to_posteriors(self, log_likelihoods: Dict[str, float]) -> Dict[str, float]:
        return log_likelihoods_to_posteriors(log_likelihoods)

    def evaluate(
        self,
        submissions: List[Dict[str, str]],
        positional_lambda: Optional[float] = None,
        n_boot: int = 800,
        matrix: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluates user probe submissions and returns attribution, CIs, OOD, and pooling diagnostics."""
        if not submissions:
            raise ValueError("No submissions provided for evaluation.")

        lam = self.positional_lambda if positional_lambda is None else positional_lambda
        lam = max(0.0, min(1.0, float(lam)))
        n_boot = max(1, int(n_boot)) if n_boot is not None else 800

        # 1. Parse submissions and detect mismatches / duplicates
        parsed, validation_warnings = self._parse_submissions(submissions)
        duplicate_warnings = self._detect_duplicates(parsed)

        # 2. Load count matrix & models synchronized with database signature
        matrix, model_names, precomp_cache = self._load_reference_state(matrix)

        # 3. Single-pass composite log-likelihood & per-decision diagnostics
        log_likelihoods: Dict[str, float] = {}
        submission_lls: List[Dict[str, float]] = [{} for _ in parsed]
        model_decision_lls: Dict[str, List[float]] = {m: [] for m in model_names}
        model_decision_diffs: Dict[str, List[float]] = {m: [] for m in model_names}
        model_decision_weights: Dict[str, List[float]] = {m: [] for m in model_names}
        dec_probe_ids: List[str] = []
        dec_sub_indices: List[int] = []
        dec_null_lls: List[float] = []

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
                tot = raw_tot if raw_tot > 0.0 else 0.0
                pre = self._get_or_build_precomp(counts_dict, pid, precomp_cache, m) if tot > 0.0 else None
                rec_ll, d_lls, d_null_lls, d_diffs, d_weights = self._score_record_detailed(
                    record, counts_dict, tot, lam=lam, precomp=pre
                )
                ll += rec_ll
                submission_lls[s_idx][m] = rec_ll
                model_decision_lls[m].extend(d_lls)
                model_decision_diffs[m].extend(d_diffs)
                model_decision_weights[m].extend(d_weights)
                if m_idx == 0:
                    dec_probe_ids.extend([pid] * len(d_weights))
                    dec_sub_indices.extend([s_idx] * len(d_weights))
                    dec_null_lls.extend(d_null_lls)

            log_likelihoods[m] = ll

        # 4. Independent fitness vs exact uniform H0
        raw_fitness: Dict[str, float] = {}
        independent_fitness: Dict[str, float] = {}
        for m in model_names:
            fit = compute_independent_fitness(model_decision_diffs[m], model_decision_weights[m])
            raw_fitness[m] = fit
            independent_fitness[m] = round(fit, 4)

        sample_m = model_names[0]
        weights_arr = np.asarray(model_decision_weights[sample_m], dtype=np.float64)
        d_factor = float(np.sum(weights_arr)) if len(weights_arr) > 0 else 1.0
        null_ll = float(np.dot(weights_arr, np.asarray(dec_null_lls, dtype=np.float64))) if len(weights_arr) > 0 else 0.0

        # 5. Closed-world posteriors & deterministic ranking
        posteriors = self._log_likelihoods_to_posteriors(log_likelihoods)
        ranked_models = sorted(
            model_names,
            key=lambda m: (-log_likelihoods[m], -raw_fitness[m], m),
        )
        top_model = ranked_models[0]
        top_fit = independent_fitness[top_model]
        top_raw_fit = raw_fitness[top_model]
        second_fit = independent_fitness[ranked_models[1]] if len(ranked_models) > 1 else 0.0
        margin = top_fit - second_fit

        # 6. Submission-level block bootstrap 68%/95% CIs & variance stats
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
            dec_sub_indices=dec_sub_indices,
            independent_fitness=independent_fitness,
            posteriors=posteriors,
            precomp_cache=precomp_cache,
        )

        # 7. Dual-baseline open-world OOD assessment (H0 + H_pop)
        ood_assessment = compute_ood_assessment(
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

        # 8. Finite-reference & Sigmoid-Jacobian sample size advisory
        sample_advisory = compute_sample_advisory(
            n_samples=len(parsed),
            n_unique_probes=len(set(r["probe_id"] for r in parsed)),
            top_ci=ci_fit_95.get(top_model, [0.0, 1.0]),
            top_raw_fit=top_raw_fit,
            top_model_stats=model_stats.get(top_model, {}),
        )

        # 9. LOO-CV calibrated scalar log-linear pooling robust attribution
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

    def _parse_submissions(
        self, submissions: List[Dict[str, str]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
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
        return parsed, validation_warnings

    @staticmethod
    def _detect_duplicates(parsed: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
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
        return duplicate_warnings

    def _load_reference_state(
        self, matrix: Optional[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], List[str], Dict[Tuple[str, str], Dict[str, Any]]]:
        sig = self._get_db_signature()
        use_cached_precomp = False
        if matrix is None:
            if self._cached_matrix is None or self._cached_matrix_sig != sig:
                self._cached_matrix = self.db.get_all_model_probe_counts()
                self._cached_precomp = {}
                self._cached_matrix_sig = sig
            matrix = self._cached_matrix
            use_cached_precomp = True

        if self._cached_models is None or self._cached_models_sig != sig:
            self._cached_models = self.db.list_models()
            self._cached_models_sig = sig
        models = self._cached_models
        model_names = [m["name"] for m in models] if models else list(matrix.keys())

        if not model_names:
            raise ValueError("No baseline models found in database. Please seed the database first.")

        precomp_cache: Dict[Tuple[str, str], Dict[str, Any]] = self._cached_precomp if use_cached_precomp else {}
        return matrix, model_names, precomp_cache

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
        return compute_ood_assessment(
            top_model=top_model,
            top_raw_fit=top_raw_fit,
            top_ll=top_ll,
            model_names=model_names,
            model_decision_lls=model_decision_lls,
            weights_arr=weights_arr,
            dec_probe_ids=dec_probe_ids,
            probe_active_models=probe_active_models,
            null_ll=null_ll,
        )

    def compute_robust_attribution(
        self,
        parsed_records: List[Dict[str, Any]],
        raw_posteriors: Dict[str, float],
        matrix: Dict[str, Dict[str, Tuple[Dict[str, float], float]]],
        model_names: List[str],
        lam: float = DEFAULT_POSITIONAL_LAMBDA,
        submission_lls: Optional[List[Dict[str, float]]] = None,
    ) -> Dict[str, Any]:
        if not parsed_records or not raw_posteriors or not model_names:
            return {}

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
                    rec_ll, _, _ = self._score_record_for_model(rec, cd, tot, lam=lam, precomp=pre)
                    sub_m_ll[m] = rec_ll
                submission_lls.append(sub_m_ll)

        return compute_robust_attribution(
            parsed_records=parsed_records,
            raw_posteriors=raw_posteriors,
            model_names=model_names,
            submission_lls=submission_lls,
            probe_calibration_weights=PROBE_CALIBRATION_WEIGHTS,
            probe_stability_data=PROBE_STABILITY_DATA,
        )

    def _compute_confidence_intervals(
        self,
        parsed_records: List[Dict[str, Any]],
        matrix: Dict[str, Dict[str, Tuple[Dict[str, float], float]]],
        model_names: List[str],
        lam: float = DEFAULT_POSITIONAL_LAMBDA,
        n_boot: int = 800,
        model_decision_diffs: Optional[Dict[str, List[float]]] = None,
        model_decision_weights: Optional[Dict[str, List[float]]] = None,
        model_decision_lls: Optional[Dict[str, List[float]]] = None,
        dec_probe_ids: Optional[List[str]] = None,
        dec_sub_indices: Optional[List[int]] = None,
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
        return compute_confidence_intervals(
            parsed_records,
            matrix,
            model_names,
            beta=self.beta,
            lam=lam,
            n_boot=n_boot,
            model_decision_diffs=model_decision_diffs,
            model_decision_weights=model_decision_weights,
            model_decision_lls=model_decision_lls,
            dec_probe_ids=dec_probe_ids,
            dec_sub_indices=dec_sub_indices,
            independent_fitness=independent_fitness,
            posteriors=posteriors,
            scorer_fn=self._score_record_detailed,
            precomp_fn=self._get_or_build_precomp,
            precomp_cache=precomp_cache,
        )
