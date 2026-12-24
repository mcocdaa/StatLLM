import itertools
import math
import os
import tempfile

import numpy as np
import pytest

from statllm.database import Database
from statllm.engine import LikelihoodEvaluator
from statllm.likelihood import (
    CVC_CONSONANTS,
    CVC_VOWELS,
    build_probe_precomp,
)
from statllm.seed_data import seed_database


@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    db = Database(path)
    seed_database(db, samples_per_probe=40)
    yield db
    for suffix in ("", "-wal", "-shm"):
        p = path + suffix
        if os.path.exists(p):
            os.remove(p)


def test_engine_array_evaluation(temp_db):
    evaluator = LikelihoodEvaluator(temp_db)
    assert evaluator.beta == pytest.approx(0.25)

    # Grok-4.7 characteristic array inputs
    submissions = [
        {"probe_id": "arr_int5", "raw_text": "[27, 83, 5, 61, 44]"},
        {"probe_id": "arr_prime5", "raw_text": "[11, 23, 47, 71, 89]"},
        {"probe_id": "arr_letter5", "raw_text": '["K", "W", "B", "R", "M"]'},
    ]

    result = evaluator.evaluate(submissions, n_boot=200)

    posteriors = result["posteriors"]
    assert pytest.approx(sum(posteriors.values()), rel=1e-4) == 1.0

    # Top model should be Grok-4.7 and match argmax(posteriors)
    assert result["top_model"] == "Grok-4.7"
    assert result["top_model"] == max(posteriors.items(), key=lambda x: x[1])[0]
    assert posteriors["Grok-4.7"] > 0.4

    ci = result["confidence_intervals"]
    assert "Grok-4.7" in ci
    lower, upper = ci["Grok-4.7"]
    assert 0.0 <= lower <= upper <= 1.0


def test_weighted_crowdsourcing_array(temp_db):
    stats_before = temp_db.get_stats()
    initial_user = stats_before["user_samples"]

    temp_db.add_sample(
        model_name="Grok-4.7",
        probe_id="arr_int5",
        raw_text="[27, 44, 83, 5, 61]",
        parsed_tokens=["27", "44", "83", "5", "61"],
        traits={"has_duplicates": False, "first_token": "27"},
        source_type="user",
        weight=0.2,
    )

    stats_after = temp_db.get_stats()
    assert stats_after["user_samples"] == initial_user + 1


def test_engine_probability_conservation(temp_db):
    """
    Verifies strict Kolmogorov probability conservation (sum P(x) == 1.0 +/- 1e-6)
    across:
    1. arr_letter5 (26 valid letters, global & positional & interpolated)
    2. arr_int_big5 (all 99,000 integers in [1000, 99999], both post-rebuild and pre-rebuild)
    3. arr_perm5 (all 120 S_5 permutations)
    4. arr_pseudo_cvc5 (all 2,205 strict CVC triples)
    """
    from statllm.probes import get_probe

    evaluator = LikelihoodEvaluator(temp_db, beta=0.25, positional_lambda=0.5)
    matrix = temp_db.get_all_model_probe_counts()

    # 1. arr_letter5 (valid domain |V|=26)
    probe_let = get_probe("arr_letter5")
    vocab_let = probe_let.allowed_elements
    assert len(vocab_let) == 26
    for m in matrix.keys():
        counts_dict, tot = matrix[m].get("arr_letter5", ({}, 0.0))
        assert tot > 0
        p_global_sum = sum(evaluator.get_token_prob(counts_dict, tot, v, 26) for v in vocab_let)
        assert abs(p_global_sum - 1.0) < 1e-6

        pre_let = build_probe_precomp(counts_dict, "arr_letter5")
        for pos in range(5):
            pt = pre_let["pos_totals"].get(pos, 0.0)
            for lam in [0.0, 0.3, 0.5, 0.8, 1.0]:
                p_interp_sum = sum(
                    evaluator.get_interpolated_token_prob(counts_dict, tot, v, pos, 26, 5, lam, pos_total=pt)
                    for v in vocab_let
                )
                assert abs(p_interp_sum - 1.0) < 1e-6

    # 2. arr_int_big5: ALL 99,000 states in [1000, 99999]
    # Construct both a post-rebuild counts dict (with len:/lpref:/pos_lpref:) and a pre-rebuild one
    big5_samples = [
        ["1234", "56789", "4210", "98765", "1299"],
        ["1234", "12345", "4210", "56789", "73421"],
        ["9999", "10000", "25000", "42100", "88888"],
    ]
    cd_post = {}
    cd_pre = {}
    for arr in big5_samples:
        for idx, tok in enumerate(arr):
            d = len(tok)
            pref = tok[:2]
            for cd in (cd_post, cd_pre):
                cd[tok] = cd.get(tok, 0.0) + 1.0
                cd[f"pos:{idx}:{tok}"] = cd.get(f"pos:{idx}:{tok}", 0.0) + 1.0
                cd[f"pref:{pref}"] = cd.get(f"pref:{pref}", 0.0) + 1.0
                cd[f"pos_pref:{idx}:{pref}"] = cd.get(f"pos_pref:{idx}:{pref}", 0.0) + 1.0
                cd[f"lead:{tok[0]}"] = cd.get(f"lead:{tok[0]}", 0.0) + 1.0
            cd_post[f"len:{d}"] = cd_post.get(f"len:{d}", 0.0) + 1.0
            cd_post[f"lpref:{d}:{pref}"] = cd_post.get(f"lpref:{d}:{pref}", 0.0) + 1.0
            cd_post[f"pos_lpref:{idx}:{d}:{pref}"] = cd_post.get(f"pos_lpref:{idx}:{d}:{pref}", 0.0) + 1.0

    for label, cd_b5 in [("post-rebuild", cd_post), ("pre-rebuild-fallback", cd_pre), ("zero-sample", {})]:
        tot_b5 = 15.0 if cd_b5 else 0.0
        pre_b5 = build_probe_precomp(cd_b5, "arr_int_big5") if tot_b5 > 0 else None
        total_p = 0.0
        for x in range(1000, 100000):
            rec = {
                "probe_id": "arr_int_big5",
                "parsed_tokens": [str(x)],
                "traits": {},
                "element_vocab_size": 99000,
                "expected_length": 5,
            }
            rec_ll, _, _ = evaluator._score_record_for_model(rec, cd_b5, tot_b5, lam=0.5, precomp=pre_b5)
            total_p += math.exp(rec_ll)
        assert abs(total_p - 1.0) < 1e-6, f"arr_int_big5 ({label}) sum={total_p}"

    # 3. arr_perm5: ALL 120 S_5 permutations
    cd_perm = {
        "perm:3,1,5,2,4": 10.0,
        "perm:2,5,1,4,3": 6.0,
        "perm:1,2,3,4,5": 2.0,
        "1": 18.0, "2": 18.0, "3": 18.0, "4": 18.0, "5": 18.0,
    }
    pre_perm = build_probe_precomp(cd_perm, "arr_perm5")
    sum_perm = 0.0
    for perm_tuple in itertools.permutations([1, 2, 3, 4, 5]):
        canon = ",".join(str(x) for x in perm_tuple)
        rec = {
            "probe_id": "arr_perm5",
            "parsed_tokens": [str(x) for x in perm_tuple],
            "traits": {"canonical_perm": canon, "has_duplicates": False},
            "element_vocab_size": 5,
            "expected_length": 5,
        }
        rec_ll, _, _ = evaluator._score_record_for_model(rec, cd_perm, 90.0, lam=0.5, precomp=pre_perm)
        sum_perm += math.exp(rec_ll)
    assert abs(sum_perm - 1.0) < 1e-6, f"arr_perm5 sum={sum_perm}"

    # Also verify arr_perm5 zero-sample H0 gives exact 50.0% Fitness
    rec_h0 = {
        "probe_id": "arr_perm5",
        "parsed_tokens": ["2", "5", "1", "4", "3"],
        "traits": {"canonical_perm": "2,5,1,4,3"},
        "element_vocab_size": 5,
        "expected_length": 5,
    }
    ll_h0, diffs_h0, weights_h0 = evaluator._score_record_for_model(rec_h0, {}, 0.0, lam=0.5)
    assert abs(ll_h0 - math.log(1.0 / 120.0)) < 1e-9
    assert diffs_h0 == [pytest.approx(0.0, abs=1e-9)]
    assert weights_h0 == [1.0]

    # 4. arr_pseudo_cvc5: ALL 2,205 strict CVC triples (even when legacy non-CVC keys exist in counts_dict!)
    cd_cvc = {
        "bak": 4.0, "pos:0:bak": 4.0, "init:b": 4.0, "vow:a": 4.0, "coda:k": 4.0,
        "mup": 3.0, "pos:0:mup": 3.0, "init:m": 3.0, "vow:u": 3.0, "coda:p": 3.0,
        "zot": 2.0, "pos:0:zot": 2.0, "init:z": 2.0, "vow:o": 2.0, "coda:t": 2.0,
        # Polluted legacy non-CVC entries must NOT distort strict CVC conservation:
        "bla": 5.0, "pos:0:bla": 5.0, "vow:l": 5.0, "coda:a": 5.0,
    }
    pre_cvc = build_probe_precomp(cd_cvc, "arr_pseudo_cvc5")
    sum_cvc = 0.0
    for c1 in CVC_CONSONANTS:
        for v in CVC_VOWELS:
            for c2 in CVC_CONSONANTS:
                rec = {
                    "probe_id": "arr_pseudo_cvc5",
                    "parsed_tokens": [c1 + v + c2],
                    "traits": {},
                    "element_vocab_size": 2205,
                    "expected_length": 5,
                }
                rec_ll, _, _ = evaluator._score_record_for_model(rec, cd_cvc, 14.0, lam=0.5, precomp=pre_cvc)
                sum_cvc += math.exp(rec_ll)
    assert abs(sum_cvc - 1.0) < 1e-6, f"arr_pseudo_cvc5 sum={sum_cvc}"


def test_source_type_and_primary_token_denominator_invariants(temp_db):
    """
    Verifies:
    1. Non-standard source_type strings normalize so total_samples == official + user.
    2. Multi-feature probes only add primary element counts (+5.0) to `tot`.
    3. Robust attribution is strictly transitive and monotonically non-increasing
       in both delta_ll (<= 0) and posterior probability (zero Condorcet cycles).
    """
    matrix_before = temp_db.get_all_model_probe_counts()
    tot_big5_before = matrix_before.get("Grok-4.7", {}).get("arr_int_big5", ({}, 0.0))[1]
    tot_cvc5_before = matrix_before.get("Grok-4.7", {}).get("arr_pseudo_cvc5", ({}, 0.0))[1]

    temp_db.add_sample(
        model_name="Grok-4.7",
        probe_id="arr_int_big5",
        raw_text="[12345, 67890, 23456, 34567, 45678]",
        parsed_tokens=["12345", "67890", "23456", "34567", "45678"],
        traits={"has_duplicates": False},
        source_type="official_api",
        weight=1.0,
    )
    temp_db.add_sample(
        model_name="Grok-4.7",
        probe_id="arr_pseudo_cvc5",
        raw_text='["bak", "mup", "zot", "ril", "ven"]',
        parsed_tokens=["bak", "mup", "zot", "ril", "ven"],
        traits={"has_duplicates": False},
        source_type="official_batch",
        weight=1.0,
    )

    stats = temp_db.get_stats()
    assert stats["total_samples"] == stats["official_samples"] + stats["user_samples"]

    matrix_after = temp_db.get_all_model_probe_counts()
    _, tot_big5_after = matrix_after["Grok-4.7"]["arr_int_big5"]
    _, tot_cvc5_after = matrix_after["Grok-4.7"]["arr_pseudo_cvc5"]
    assert pytest.approx(tot_big5_after - tot_big5_before, abs=1e-6) == 5.0
    assert pytest.approx(tot_cvc5_after - tot_cvc5_before, abs=1e-6) == 5.0

    evaluator = LikelihoodEvaluator(temp_db)
    res = evaluator.evaluate([
        {"probe_id": "arr_int_big5", "raw_text": "[12345, 67890, 23456, 34567, 45678]"},
        {"probe_id": "arr_pseudo_cvc5", "raw_text": '["bak", "mup", "zot", "ril", "ven"]'},
    ], n_boot=200)

    robust = res["robust_attribution"]
    assert robust["calibration_method"] == "loo_cv_log_linear_pooling"
    assert "probe_weights" in robust
    assert robust["margin_pct"] >= 0.0

    mb = robust["model_breakdown"]
    assert len(mb) >= 2
    assert mb[0]["delta_ll"] == 0.0
    for i in range(len(mb)):
        assert mb[i]["delta_ll"] <= 0.0
    for i in range(len(mb) - 1):
        assert mb[i]["delta_ll"] >= mb[i + 1]["delta_ll"]
        assert mb[i]["posterior"] >= mb[i + 1]["posterior"]


def test_bootstrap_posterior_ci_containment_and_simplex_bounds(temp_db):
    """
    Verifies vectorized n_boot bootstrap CIs:
    - All ci_post_95 and ci_post_68 bounds lie strictly in [0.0, 1.0].
    - Point estimates posteriors[m] and independent_fitness[m] are strictly contained
      within both 68% and 95% intervals for EVERY model.
    - Reproducible across repeated runs with same input, and fallback path matches evaluate().
    """
    evaluator = LikelihoodEvaluator(temp_db)
    subs = [
        {"probe_id": "arr_int5", "raw_text": "[27, 83, 5, 61, 44]"},
        {"probe_id": "arr_letter5", "raw_text": '["K", "W", "B", "R", "M"]'},
        {"probe_id": "arr_prime5", "raw_text": "[11, 23, 47, 71, 89]"},
        {"probe_id": "arr_color5", "raw_text": '["蓝", "红", "紫", "绿", "黄"]'},
    ]
    res1 = evaluator.evaluate(subs, n_boot=400)
    res2 = evaluator.evaluate(subs, n_boot=400)

    assert res1["confidence_intervals_posteriors"] == res2["confidence_intervals_posteriors"]
    assert res1["confidence_intervals_95"] == res2["confidence_intervals_95"]

    for m, post in res1["posteriors"].items():
        lo95, hi95 = res1["confidence_intervals_posteriors"][m]
        lo68, hi68 = res1["confidence_intervals_posteriors_68"][m]
        p_r = round(post, 4)
        assert 0.0 <= lo95 <= lo68 <= p_r <= hi68 <= hi95 <= 1.0

        fit = res1["independent_fitness"][m]
        flo95, fhi95 = res1["confidence_intervals_95"][m]
        flo68, fhi68 = res1["confidence_intervals_68"][m]
        assert 0.0 <= flo95 <= flo68 <= fit <= fhi68 <= fhi95 <= 1.0
        assert res1["model_statistics"][m]["n_boot"] == 400

    # Direct fallback call without precomputed decision arrays must agree with evaluate()
    matrix = temp_db.get_all_model_probe_counts()
    model_names = list(res1["posteriors"].keys())
    f95, _, p95, _, _ = evaluator._compute_confidence_intervals(
        res1["parsed_submissions"], matrix, model_names, lam=0.5, n_boot=400
    )
    assert f95 == res1["confidence_intervals_95"]
    assert p95 == res1["confidence_intervals_posteriors"]


def test_robust_attribution_unconditional_monotonicity_no_cycles(temp_db):
    """
    Confirms scalar log-linear pooling can NEVER produce Condorcet cycles
    even under adversarially competing multi-probe log-likelihoods.
    """
    evaluator = LikelihoodEvaluator(temp_db)
    models = ["ModelA", "ModelB", "ModelC"]
    parsed = [
        {"probe_id": "arr_int5", "parsed_tokens": ["1", "2", "3", "4", "5"], "traits": {}, "element_vocab_size": 100, "expected_length": 5},
        {"probe_id": "arr_letter5", "parsed_tokens": ["A", "B", "C", "D", "E"], "traits": {}, "element_vocab_size": 26, "expected_length": 5},
        {"probe_id": "arr_prime5", "parsed_tokens": ["2", "3", "5", "7", "11"], "traits": {}, "element_vocab_size": 25, "expected_length": 5},
    ]
    # Classic Condorcet cycle preference order across 3 probes:
    # Probe 1: A > B > C, Probe 2: B > C > A, Probe 3: C > A > B
    cyclic_lls = [
        {"ModelA": -10.0, "ModelB": -12.0, "ModelC": -15.0},
        {"ModelA": -15.0, "ModelB": -10.0, "ModelC": -12.0},
        {"ModelA": -12.0, "ModelB": -15.0, "ModelC": -10.0},
    ]
    raw_post = {"ModelA": 0.34, "ModelB": 0.33, "ModelC": 0.33}
    robust = evaluator.compute_robust_attribution(
        parsed_records=parsed,
        raw_posteriors=raw_post,
        matrix={},
        model_names=models,
        lam=0.5,
        submission_lls=cyclic_lls,
    )
    mb = robust["model_breakdown"]
    assert mb[0]["delta_ll"] == 0.0
    assert robust["margin_pct"] >= 0.0
    for i in range(len(mb)):
        assert mb[i]["delta_ll"] <= 0.0
    for i in range(len(mb) - 1):
        assert mb[i]["delta_ll"] >= mb[i + 1]["delta_ll"]
        assert mb[i]["posterior"] >= mb[i + 1]["posterior"]


def test_ood_assessment_structure_and_uniform_noise_flagging(temp_db):
    """
    Verifies ood_assessment schema and that uniform-random out-of-distribution inputs
    are flagged with is_ood_suspect=True and ood_level='ood_suspect'.
    """
    evaluator = LikelihoodEvaluator(temp_db)

    # Strong in-distribution Grok-4.7 inputs
    id_res = evaluator.evaluate([
        {"probe_id": "arr_int5", "raw_text": "[27, 83, 5, 61, 44]"},
        {"probe_id": "arr_prime5", "raw_text": "[11, 23, 47, 71, 89]"},
        {"probe_id": "arr_letter5", "raw_text": '["K", "W", "B", "R", "M"]'},
    ], n_boot=200)

    ood = id_res["ood_assessment"]
    for key in (
        "top_vs_null_fitness",
        "top_vs_pop_ll_gain",
        "mean_ll_gain_vs_pop",
        "pop_specificity",
        "is_ood_suspect",
        "ood_level",
        "ood_reason_en",
        "ood_reason_zh",
    ):
        assert key in ood
    assert ood["ood_level"] in ("in_distribution", "ambiguous", "ood_suspect")
    assert 0.0 <= ood["pop_specificity"] <= 1.0
    assert ood["ood_level"] == "in_distribution"
    assert ood["is_ood_suspect"] is False

    # Pure uniform noise over rare/unfavored tokens across multiple rounds -> flagged OOD
    rng = np.random.default_rng(12345)
    noise_subs = []
    for _ in range(4):
        nums = [int(x) for x in rng.integers(1, 101, size=5)]
        lets = [chr(int(x)) for x in rng.integers(65, 91, size=5)]
        noise_subs.append({"probe_id": "arr_int5", "raw_text": str(nums)})
        noise_subs.append({"probe_id": "arr_letter5", "raw_text": str(lets).replace("'", '"')})
    noise_res = evaluator.evaluate(noise_subs, n_boot=200)
    noise_ood = noise_res["ood_assessment"]
    assert noise_ood["is_ood_suspect"] is True
    assert noise_ood["ood_level"] == "ood_suspect"
    assert noise_ood["top_vs_null_fitness"] < 0.55


def test_sample_advisory_respects_ref_var_floor(temp_db):
    """
    Verifies sample_advisory honestly accounts for finite reference-DB variance floor
    (does not claim an impossible 42.3% reduction at large n).
    """
    evaluator = LikelihoodEvaluator(temp_db)
    base_subs = [
        {"probe_id": "arr_int5", "raw_text": "[27, 83, 5, 61, 44]"},
        {"probe_id": "arr_prime5", "raw_text": "[11, 23, 47, 71, 89]"},
        {"probe_id": "arr_letter5", "raw_text": '["K", "W", "B", "R", "M"]'},
    ]
    res_small = evaluator.evaluate(base_subs, n_boot=200)
    res_large = evaluator.evaluate(base_subs * 20, n_boot=200)

    adv_small = res_small["sample_advisory"]
    adv_large = res_large["sample_advisory"]
    assert adv_small["reduction_pct"] > adv_large["reduction_pct"]
    assert adv_large["reduction_pct"] < 30.0
    assert adv_large["expected_span_pct"] >= adv_large["ref_floor_span_pct"] - 0.2
