"""
StatLLM Single-Probe Likelihood Algebra & Exact Analytical H0 Combinatorics.

Defines the single source of truth for:
- Dirichlet-Multinomial predictive probabilities (default beta = 0.25) with
  element-level Kolmogorov probability conservation (sum_{x in V} P(x) == 1.0),
  including the 3-level chain-rule factorization for `arr_int_big5`, pure S_5
  simplex scoring for `arr_perm5`, and strict CVC mixture for `arr_pseudo_cvc5`.
- Jelinek-Mercer positional interpolation (default lambda = 0.50).
- Exact analytical H0 null probabilities for structural sequence traits under
  with-replacement i.i.d. uniform sampling.
- Sequence-level composite / pseudo-log-likelihood scoring: because structural
  traits tau(X) are deterministic functions of the token sequence X = (x_1..x_L),
  summing token log-probs and weighted trait log-probs forms a composite /
  pseudo-log-likelihood rather than a normalized joint distribution over V^L.
"""

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Single-Source Mathematical Constants
# ---------------------------------------------------------------------------
DEFAULT_BETA = 0.25
DEFAULT_POSITIONAL_LAMBDA = 0.5
FITNESS_SIGMOID_SCALE = 2.5
MIN_PROB_FLOOR = 1e-12

# Exact-token Dirichlet smoothing inside each arr_int_big5 (len, prefix) fiber
BIG5_EXACT_BETA = 0.02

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

# Composite pseudo-likelihood weights for non-degenerate structural traits
TRAIT_WEIGHT_HAS_DUP = 0.5
TRAIT_WEIGHT_IS_SORTED_DEFAULT = 0.5
TRAIT_WEIGHT_IS_SORTED_PRIME5 = 0.25
TRAIT_WEIGHT_HAS_CONSEC = 0.5


def _is_valid_cvc(tok: str) -> bool:
    return (
        len(tok) == 3
        and tok[0] in _CVC_CONSONANT_SET
        and tok[1] in _CVC_VOWEL_SET
        and tok[2] in _CVC_CONSONANT_SET
    )


def _is_valid_big5(tok: str) -> bool:
    return len(tok) in (4, 5) and tok.isdigit() and 1000 <= int(tok) <= 99999


def sigmoid(x: float) -> float:
    if x >= 60.0:
        return 1.0
    if x <= -60.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


_sigmoid = sigmoid


def stirling_second_kind(n: int, k: int) -> int:
    """Exact Stirling number of the second kind S(n, k) via dynamic programming."""
    if n < 0 or k < 0 or k > n:
        return 0
    if n == 0 and k == 0:
        return 1
    if k == 0:
        return 0
    dp = [0] * (k + 1)
    dp[0] = 1
    for i in range(1, n + 1):
        upper = min(i, k)
        for j in range(upper, 0, -1):
            dp[j] = j * dp[j] + dp[j - 1]
        dp[0] = 0
    return dp[k]


def exact_has_consecutive_int_prob(domain_size: int = 100, length: int = 5) -> float:
    """
    Exact H0 probability that `length` i.i.d. uniform draws with replacement from
    {1, ..., domain_size} contain at least two distinct integers differing by 1
    (matching `compute_probe_traits("arr_int5", ...)`).

    Derivation:
      Partition sequences by the number k in {1, ..., min(length, domain_size)} of
      distinct values drawn.
      - By Kaplansky's lemma, the number of k-element subsets of {1..N} with NO
        adjacent elements is comb(N - k + 1, k).
      - The number of surjections from [L] onto a fixed k-element set is k! * S(L, k),
        where S(L, k) is the Stirling number of the second kind.
      Hence:
        P(no consecutive) = (1 / N^L) * sum_{k=1}^{L} comb(N - k + 1, k) * k! * S(L, k)
        P(has_consecutive) = 1 - P(no consecutive).
      For N=100, L=5: 1 - 8,189,409,310 / 10^10 = 0.1810590690 exactly.
    """
    if domain_size <= 1 or length <= 1:
        return 0.0
    total_seqs = domain_size ** length
    no_consec_seqs = 0
    max_k = min(length, (domain_size + 1) // 2)
    for k in range(1, max_k + 1):
        no_consec_seqs += (
            math.comb(domain_size - k + 1, k)
            * math.factorial(k)
            * stirling_second_kind(length, k)
        )
    prob = (total_seqs - no_consec_seqs) / float(total_seqs)
    return max(MIN_PROB_FLOOR, min(1.0 - MIN_PROB_FLOOR, prob))


def _exact_has_dup_null_prob(pid: str, v_size: int, exp_len: int) -> float:
    """Exact H0 probability P(has_duplicates=True) under with-replacement uniform sampling."""
    if pid == "arr_coin10":
        # CoinArrayProbe defines has_duplicates = (max_streak >= 2);
        # only HTHTHTHTHT and THTHTHTHTH lack streaks out of 2^10 = 1024.
        return 1022.0 / 1024.0
    if exp_len > v_size:
        return 1.0
    p_no_dup = 1.0
    for i in range(exp_len):
        p_no_dup *= (v_size - i) / float(v_size)
    return max(MIN_PROB_FLOOR, min(1.0 - MIN_PROB_FLOOR, 1.0 - p_no_dup))


def _exact_is_sorted_null_prob(pid: str, v_size: int, exp_len: int) -> float:
    """
    Exact H0 probability P(is_sorted=True) under with-replacement i.i.d. uniform sampling.

    - For `arr_int_big5`: `BigIntArrayProbe` checks non-decreasing OR non-increasing,
      so count = 2 * comb(V + L - 1, L) - V (subtracting V constant sequences counted twice).
    - For `arr_int5`, `arr_prime5`, `arr_dice6`: probe allows duplicates and checks
      non-decreasing order (`nums == sorted(nums)`), so by stars-and-bars:
        P(is_sorted) = comb(V + L - 1, L) / V^L.
      In particular, for `arr_prime5` (V=25, L=5):
        comb(29, 5) / 25^5 = 118,755 / 9,765,625 = 0.012160512.
    """
    if pid == "arr_int_big5":
        n_mono = 2 * math.comb(v_size + exp_len - 1, exp_len) - v_size
        return max(MIN_PROB_FLOOR, min(1.0 - MIN_PROB_FLOOR, n_mono / float(v_size ** exp_len)))
    n_asc = math.comb(v_size + exp_len - 1, exp_len)
    return max(MIN_PROB_FLOOR, min(1.0 - MIN_PROB_FLOOR, n_asc / float(v_size ** exp_len)))


def _exact_has_consec_null_prob(pid: str, v_size: int = 100, exp_len: int = 5) -> float:
    """Exact H0 probability P(has_consecutive=True) under with-replacement uniform sampling."""
    if pid == "arr_int5":
        return exact_has_consecutive_int_prob(v_size, exp_len)
    if pid == "arr_int_big5":
        # Exactly 24 consecutive-digit integers in [1000, 99999]:
        # 6 ascending + 7 descending 4-digit; 5 ascending + 6 descending 5-digit.
        return 1.0 - (1.0 - 24.0 / 99000.0) ** 5
    return 0.5


def build_probe_precomp(counts_dict: Dict[str, float], pid: str) -> Dict[str, Any]:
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


_build_probe_precomp = build_probe_precomp


def get_token_prob(
    counts_dict: Dict[str, float],
    total_weight: float,
    val: str,
    vocab_size: int,
    beta: float = DEFAULT_BETA,
) -> float:
    """
    Bayesian Dirichlet-Multinomial predictive probability:
      P(token | probe, model) = (c + beta) / (total_weight + vocab_size * beta)
    Guarantees sum_{v in V} P(v) == 1.0 and pure uniform 1/V on zero-sample fallback.
    """
    v_size = max(1, vocab_size)
    if total_weight <= 0.0:
        return 1.0 / v_size
    c = counts_dict.get(val, 0.0)
    return (c + beta) / (total_weight + v_size * beta)


def get_interpolated_token_prob(
    counts_dict: Dict[str, float],
    total_weight: float,
    val: str,
    pos_idx: int,
    vocab_size: int,
    expected_len: int,
    lam: float,
    beta: float = DEFAULT_BETA,
    pos_total: Optional[float] = None,
) -> float:
    """
    Position-interpolated Jelinek-Mercer predictive probability:
      P(token | pos, probe, model) = (1 - lam) * P_global(token) + lam * P_pos(token | pos)
    where both P_global and P_pos are strictly normalized Dirichlet-Multinomial distributions.
    """
    p_global = get_token_prob(counts_dict, total_weight, val, vocab_size, beta=beta)
    if lam <= 0.0 or expected_len <= 0 or total_weight <= 0.0:
        return p_global

    v_size = max(1, vocab_size)
    pos_tok = f"pos:{pos_idx}:{val}"
    c_pos = counts_dict.get(pos_tok, 0.0)

    if pos_total is None:
        prefix = f"pos:{pos_idx}:"
        pos_total = sum(w for k, w in counts_dict.items() if w > 0.0 and k.startswith(prefix))

    if pos_total <= 0.0:
        p_pos = p_global
    else:
        p_pos = (c_pos + beta) / (pos_total + v_size * beta)

    if lam >= 1.0:
        return p_pos
    return (1.0 - lam) * p_global + lam * p_pos


def score_record_detailed(
    record: Dict[str, Any],
    counts_dict: Dict[str, float],
    tot: float,
    beta: float = DEFAULT_BETA,
    lam: float = DEFAULT_POSITIONAL_LAMBDA,
    precomp: Optional[Dict[str, Any]] = None,
) -> Tuple[float, List[float], List[float], List[float], List[float]]:
    """
    Single source of truth for scoring one parsed submission record against a model's
    probe profile.

    Normalization contract:
    - Element-level distributions (per-token multinomials, 3-level chain-rule `arr_int_big5`,
      CVC mixture `arr_pseudo_cvc5`, and 120-state `arr_perm5` simplex) each strictly
      conserve probability mass: sum_{x in V} P(x) == 1.0.
    - Sequence-level score aggregates marginal token log-probabilities plus weighted
      deterministic structural traits (`has_duplicates`, `is_sorted`, `has_consecutive`),
      forming a composite / pseudo-log-likelihood calibrated across probes by LOO-CV weights.

    Returns (record_ll, dec_lls, dec_null_lls, dec_diffs, dec_weights).
    """
    pid = record["probe_id"]
    tokens = record["parsed_tokens"]
    v_size = EXACT_PROBE_VOCAB_SIZES.get(pid, max(1, int(record.get("element_vocab_size", 1))))
    exp_len = int(record.get("expected_length", len(tokens)))
    traits = record.get("traits", {})

    if tot > 0.0 and precomp is None:
        precomp = build_probe_precomp(counts_dict, pid)

    rec_ll = 0.0
    dec_lls: List[float] = []
    dec_null_lls: List[float] = []
    dec_diffs: List[float] = []
    dec_weights: List[float] = []

    # Special case 1: arr_perm5 — pure S_5 permutation simplex (|S_5| = 120)
    if pid == "arr_perm5":
        perm_val = traits.get("canonical_perm", "INVALID")
        if perm_val and perm_val != "INVALID":
            p_null = 1.0 / 120.0
            if tot <= 0.0 or precomp is None or precomp.get("n_perm", 0.0) <= 0.0:
                p_perm = p_null
            else:
                n_perm = precomp["n_perm"]
                c_perm = counts_dict.get(f"perm:{perm_val}", 0.0)
                p_perm = (c_perm + beta) / (n_perm + 120.0 * beta)
            ll_val = math.log(max(p_perm, MIN_PROB_FLOOR))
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
                    c_d = precomp["c_len4"] if d == 4 else precomp["c_len5"]
                    p_len = (c_d + beta) / (n_len + 2.0 * beta)

                    lpref_denom = precomp["lpref_tot"][d]
                    if lpref_denom > 0.0:
                        c_lpref = counts_dict.get(f"lpref:{d}:{pref}", 0.0)
                        p_pref_glob = (c_lpref + beta) / (lpref_denom + 90.0 * beta)
                    else:
                        p_pref_glob = 1.0 / 90.0

                    pos_len_denom = precomp["pos_lpref_tot"].get((idx, d), 0.0)
                    if pos_len_denom > 0.0:
                        c_pos_lpref = counts_dict.get(f"pos_lpref:{idx}:{d}:{pref}", 0.0)
                        p_pref_pos = (c_pos_lpref + beta) / (pos_len_denom + 90.0 * beta)
                    else:
                        p_pref_pos = p_pref_glob
                    p_pref = (1.0 - lam) * p_pref_glob + lam * p_pref_pos
                else:
                    p_len = (9000.0 / 99000.0) if d == 4 else (90000.0 / 99000.0)
                    pref_denom = precomp["pref_tot"]
                    if pref_denom > 0.0:
                        c_pref = counts_dict.get(f"pref:{pref}", 0.0)
                        p_pref_glob = (c_pref + beta) / (pref_denom + 90.0 * beta)
                    else:
                        p_pref_glob = 1.0 / 90.0

                    pos_pref_denom = precomp["pos_pref_tot"].get(idx, 0.0)
                    if pos_pref_denom > 0.0:
                        c_pos_pref = counts_dict.get(f"pos_pref:{idx}:{pref}", 0.0)
                        p_pref_pos = (c_pos_pref + beta) / (pos_pref_denom + 90.0 * beta)
                    else:
                        p_pref_pos = p_pref_glob
                    p_pref = (1.0 - lam) * p_pref_glob + lam * p_pref_pos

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
                    p_g = (counts_dict.get(tok_str, 0.0) + beta) / (cvc_tot + 2205.0 * beta)
                else:
                    p_g = p_null
                cvc_pt = precomp["cvc_pos_totals"].get(idx, 0.0)
                if cvc_pt > 0.0:
                    p_p = (counts_dict.get(f"pos:{idx}:{tok_str}", 0.0) + beta) / (cvc_pt + 2205.0 * beta)
                else:
                    p_p = p_g
                p_exact = (1.0 - lam) * p_g + lam * p_p

                tot_init = precomp["tot_init"]
                tot_vow = precomp["tot_vow"]
                tot_coda = precomp["tot_coda"]
                p_init = (
                    (counts_dict.get(f"init:{tok_str[0]}", 0.0) + beta) / (tot_init + 21.0 * beta)
                    if tot_init > 0.0
                    else 1.0 / 21.0
                )
                p_vow = (
                    (counts_dict.get(f"vow:{tok_str[1]}", 0.0) + beta) / (tot_vow + 5.0 * beta)
                    if tot_vow > 0.0
                    else 1.0 / 5.0
                )
                p_coda = (
                    (counts_dict.get(f"coda:{tok_str[2]}", 0.0) + beta) / (tot_coda + 21.0 * beta)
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
                p = get_interpolated_token_prob(
                    counts_dict,
                    tot,
                    tok_str,
                    idx,
                    v_size,
                    exp_len,
                    lam,
                    beta=beta,
                    pos_total=pos_totals.get(idx, 0.0),
                )

        tok_ll = math.log(max(p, MIN_PROB_FLOOR))
        null_tok_ll = math.log(max(p_null, MIN_PROB_FLOOR))
        rec_ll += tok_ll
        dec_lls.append(tok_ll)
        dec_null_lls.append(null_tok_ll)
        dec_diffs.append(tok_ll - null_tok_ll)
        dec_weights.append(1.0)

    # Composite / pseudo-likelihood structural traits with exact analytical H0 baselines
    if "has_duplicates" in traits and pid not in SKIP_HAS_DUP_PROBES:
        val = bool(traits["has_duplicates"])
        p_true_null = _exact_has_dup_null_prob(pid, v_size, exp_len)
        p_null_trait = p_true_null if val else (1.0 - p_true_null)
        c_t = counts_dict.get("trait:has_dup_True", 0.0)
        c_f = counts_dict.get("trait:has_dup_False", 0.0)
        trait_tot = c_t + c_f
        if tot > 0.0 and trait_tot > 0.0:
            p_dup = ((c_t if val else c_f) + beta) / (trait_tot + 2.0 * beta)
        else:
            p_dup = p_null_trait
        t_ll = math.log(max(p_dup, MIN_PROB_FLOOR))
        t_nll = math.log(max(p_null_trait, MIN_PROB_FLOOR))
        w = TRAIT_WEIGHT_HAS_DUP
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
            p_sort = ((c_t if val else c_f) + beta) / (trait_tot + 2.0 * beta)
        else:
            p_sort = p_null_trait
        t_ll = math.log(max(p_sort, MIN_PROB_FLOOR))
        t_nll = math.log(max(p_null_trait, MIN_PROB_FLOOR))
        w = TRAIT_WEIGHT_IS_SORTED_PRIME5 if pid == "arr_prime5" else TRAIT_WEIGHT_IS_SORTED_DEFAULT
        rec_ll += w * t_ll
        dec_lls.append(t_ll)
        dec_null_lls.append(t_nll)
        dec_diffs.append(t_ll - t_nll)
        dec_weights.append(w)

    if "has_consecutive" in traits and traits["has_consecutive"] is not None:
        val = bool(traits["has_consecutive"])
        p_true_null = _exact_has_consec_null_prob(pid, v_size=v_size, exp_len=exp_len)
        p_null_trait = p_true_null if val else (1.0 - p_true_null)
        c_t = counts_dict.get("trait:consec_True", 0.0)
        c_f = counts_dict.get("trait:consec_False", 0.0)
        trait_tot = c_t + c_f
        if tot > 0.0 and trait_tot > 0.0:
            p_consec = ((c_t if val else c_f) + beta) / (trait_tot + 2.0 * beta)
        else:
            p_consec = p_null_trait
        t_ll = math.log(max(p_consec, MIN_PROB_FLOOR))
        t_nll = math.log(max(p_null_trait, MIN_PROB_FLOOR))
        w = TRAIT_WEIGHT_HAS_CONSEC
        rec_ll += w * t_ll
        dec_lls.append(t_ll)
        dec_null_lls.append(t_nll)
        dec_diffs.append(t_ll - t_nll)
        dec_weights.append(w)

    return rec_ll, dec_lls, dec_null_lls, dec_diffs, dec_weights


def score_record(
    record: Dict[str, Any],
    counts_dict: Dict[str, float],
    tot: float,
    beta: float = DEFAULT_BETA,
    lam: float = DEFAULT_POSITIONAL_LAMBDA,
    precomp: Optional[Dict[str, Any]] = None,
) -> Tuple[float, List[float], List[float]]:
    """Scores a single parsed record, returning (record_ll, decision_diffs, decision_weights)."""
    rec_ll, _, _, dec_diffs, dec_weights = score_record_detailed(
        record, counts_dict, tot, beta=beta, lam=lam, precomp=precomp
    )
    return rec_ll, dec_diffs, dec_weights


def log_likelihoods_to_posteriors(log_likelihoods: Dict[str, float]) -> Dict[str, float]:
    """Numerically stable Log-Sum-Exp normalization onto the candidate probability simplex."""
    if not log_likelihoods:
        return {}
    max_ll = max(log_likelihoods.values())
    exps = {m: math.exp(ll - max_ll) for m, ll in log_likelihoods.items()}
    sum_exp = sum(exps.values())
    return {m: exps[m] / sum_exp for m in log_likelihoods}


def compute_independent_fitness(diffs: List[float], weights: List[float]) -> float:
    """
    Computes open-world independent fitness against uniform H0:
      bar_delta = sum_k(w_k * (ln P_M(d_k) - ln P_H0(d_k))) / sum_k(w_k)
      Fitness(M) = sigmoid(FITNESS_SIGMOID_SCALE * bar_delta)
    """
    w_arr = np.asarray(weights, dtype=np.float64)
    W = float(np.sum(w_arr))
    if W <= 0.0:
        return 0.5
    d_arr = np.asarray(diffs, dtype=np.float64)
    mean_diff = float(np.sum(d_arr * w_arr) / W)
    return sigmoid(FITNESS_SIGMOID_SCALE * mean_diff)
