"""
StatLLM Multi-Probe Evidence Pooling & Open-World OOD Diagnostics.

Provides:
- LOO-CV calibrated scalar log-linear pooling:
    LL_cal(m) = sum_r w_{probe(r)} * LL_r(m)
  inducing a total preorder on finite candidate set M with deterministic
  lexicographic tie-breaking (-calibrated_ll, -raw_posterior, model_name),
  algebraically eliminating Condorcet cycles and guaranteeing delta_ll <= 0.
- Dual-baseline open-world OOD assessment against Uniform H0 and the empirical
  equal-mixture pooled-LLM population background H_pop.
"""

import math
from typing import Any, Dict, List, Optional

import numpy as np

from statllm.likelihood import (
    FITNESS_SIGMOID_SCALE,
    MIN_PROB_FLOOR,
    log_likelihoods_to_posteriors,
    sigmoid,
)

# Single-source calibration weight bounds and composite LOO-CV objective weights
# (shared with scripts/build_stability_data.py)
CALIBRATION_WEIGHT_MIN = 0.15
CALIBRATION_WEIGHT_MAX = 1.50
CALIBRATION_OBJECTIVE_WEIGHTS: Dict[str, float] = {
    "core": 0.55,
    "all": 0.30,
    "single": 0.15,
    "l2_prior": 0.01,
}


def compute_ood_assessment(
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
    population distribution H_pop (equal mixture of active baseline models' predictive
    probabilities per decision), computed directly from evaluated decision log-probs.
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

    pop_ll = 0.0
    max_active_models = 0
    for j in range(n_dec):
        pid = dec_probe_ids[j]
        active = probe_active_models.get(pid, [])
        if len(active) > max_active_models:
            max_active_models = len(active)
        if active:
            p_pop_j = sum(math.exp(model_decision_lls[m][j]) for m in active) / float(len(active))
            pop_ll += float(weights_arr[j]) * math.log(max(p_pop_j, MIN_PROB_FLOOR))
        else:
            pop_ll += float(weights_arr[j]) * (null_ll / W)

    pop_ll_gain = top_ll - pop_ll
    mean_diff_vs_pop = pop_ll_gain / W if W > 0.0 else 0.0
    pop_specificity = sigmoid(FITNESS_SIGMOID_SCALE * mean_diff_vs_pop)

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


def compute_robust_attribution(
    parsed_records: List[Dict[str, Any]],
    raw_posteriors: Dict[str, float],
    model_names: List[str],
    submission_lls: List[Dict[str, float]],
    probe_calibration_weights: Optional[Dict[str, float]] = None,
    probe_stability_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Computes LOO-CV Calibrated Scalar Log-Linear Pooling Robust Attribution:
        LL_cal(m) = sum_{r in parsed} w_{probe(r)} * LL_r(m),  w_p in [0.15, 1.50]

    Induces a finite-set total preorder broken deterministically by
    (-calibrated_ll, -raw_posterior, model_name), guaranteeing strict transitivity,
    zero Condorcet cycles, and delta_ll(m) = LL_cal(m) - LL_cal(m*) <= 0.0.
    """
    if not parsed_records or not raw_posteriors or not model_names:
        return {}

    cal_weights = probe_calibration_weights or {}
    stab_data = probe_stability_data or {}

    sorted_raw = sorted(raw_posteriors.items(), key=lambda x: (-x[1], x[0]))
    top_raw_model, top_raw_prob = sorted_raw[0]

    # 1. Per-probe scalar calibration weights in [CALIBRATION_WEIGHT_MIN, CALIBRATION_WEIGHT_MAX]
    probe_weights: Dict[str, float] = {}
    sub_weights: List[float] = []
    for rec in parsed_records:
        pid = rec["probe_id"]
        w_p = float(cal_weights.get(pid, 1.0))
        w_p = max(CALIBRATION_WEIGHT_MIN, min(CALIBRATION_WEIGHT_MAX, w_p))
        probe_weights[pid] = round(w_p, 4)
        sub_weights.append(w_p)

    # 2. Strictly additive calibrated composite log-likelihoods
    calibrated_lls: Dict[str, float] = {
        m: sum(
            sub_weights[s_idx] * submission_lls[s_idx][m]
            for s_idx in range(len(parsed_records))
        )
        for m in model_names
    }

    # 3. Finite-set total preorder + deterministic lexicographic tie-breaking
    sorted_candidates = sorted(
        model_names,
        key=lambda m: (-calibrated_lls[m], -raw_posteriors.get(m, 0.0), m),
    )
    robust_top_model = sorted_candidates[0]
    robust_runner_up = sorted_candidates[1] if len(sorted_candidates) > 1 else robust_top_model

    top_cal_ll = calibrated_lls[robust_top_model]
    rel_deltas = {m: calibrated_lls[m] - top_cal_ll for m in model_names}

    robust_post_raw = log_likelihoods_to_posteriors(calibrated_lls)
    robust_post = {m: round(float(robust_post_raw[m]), 4) for m in model_names}
    robust_top_prob = robust_post[robust_top_model]
    robust_runner_up_prob = robust_post.get(robust_runner_up, 0.0)
    margin_pct = round(
        max(
            0.0,
            float((robust_post_raw[robust_top_model] - robust_post_raw.get(robust_runner_up, 0.0)) * 100.0),
        ),
        1,
    )

    is_flipped = robust_top_model != top_raw_model

    # 4. Multi-model monotonic breakdown
    model_breakdown = []
    for rank, m in enumerate(sorted_candidates, 1):
        probe_contribs = []
        for s_idx, rec in enumerate(parsed_records):
            pid = rec["probe_id"]
            w_p = round(float(sub_weights[s_idx]), 3)
            raw_d = submission_lls[s_idx][m] - submission_lls[s_idx][robust_top_model]
            stab_entry = stab_data.get(pid, {})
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

        delta_val = 0.0 if rank == 1 else min(0.0, round(float(rel_deltas[m]), 3))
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
        stab_entry = stab_data.get(pid, {})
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
