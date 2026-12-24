"""
Mathematical, Statistical, and Governance Invariant Machine Guards for StatLLM.

Protects:
1. Exact analytical H0 combinatorics (`arr_prime5` is_sorted, `arr_int5` has_consecutive,
   `arr_int_big5` has_consecutive) verified against independent DP & brute-force enumeration.
2. Single-source formula identities & doc/UI synchronization (`README.md`, `README_CN.md`,
   `web/static/index.html`, `web/static/methodology_i18n.js`).
3. Probe-stratified submission-level block bootstrap modes & within-array correlation.
4. Finite-set total preorder + deterministic tie-breaking on discrete count ties.
5. Unified collector CLI `--dry-run` contract.
6. Zero workstation host-path leaks across tracked files.
"""

import itertools
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import pytest

from statllm.database import Database
from statllm.engine import LikelihoodEvaluator
from statllm.likelihood import (
    BIG5_EXACT_BETA,
    DEFAULT_BETA,
    DEFAULT_POSITIONAL_LAMBDA,
    FITNESS_SIGMOID_SCALE,
    _exact_has_consec_null_prob,
    _exact_has_dup_null_prob,
    _exact_is_sorted_null_prob,
    compute_independent_fitness,
    exact_has_consecutive_int_prob,
    sigmoid,
    stirling_second_kind,
)
from statllm.pooling import (
    CALIBRATION_OBJECTIVE_WEIGHTS,
    CALIBRATION_WEIGHT_MAX,
    CALIBRATION_WEIGHT_MIN,
    compute_robust_attribution,
)
from statllm.probes import compute_probe_traits
from statllm.seed_data import seed_database
from statllm.uncertainty import REF_VAR_SCALE

REPO_ROOT = Path(__file__).resolve().parent.parent


def _dp_has_consecutive_prob(domain_size: int, length: int) -> float:
    """
    Independent exact dynamic program computing P(has_consecutive) for `length` i.i.d.
    uniform draws with replacement from {1, ..., domain_size}.
    Uses subset-size DP over non-adjacent subsets (distinct from Stirling formula).
    """
    # Number of ways to pick k non-adjacent elements from {1..N}: f(N, k)
    # Recurrence: f(n, 0) = 1; f(n, k) = f(n-1, k) + f(n-2, k-1)
    max_k = min(length, (domain_size + 1) // 2)
    f = [[0] * (max_k + 1) for _ in range(domain_size + 1)]
    for n in range(domain_size + 1):
        f[n][0] = 1
    if max_k >= 1:
        f[1][1] = 1
    for n in range(2, domain_size + 1):
        for k in range(1, max_k + 1):
            f[n][k] = f[n - 1][k] + f[n - 2][k - 1]

    # Number of surjections from [L] onto [k] via inclusion-exclusion:
    # surj(L, k) = sum_{j=0}^{k} (-1)^j * comb(k, j) * (k - j)^L
    no_consec = 0
    for k in range(1, max_k + 1):
        surj = sum(((-1) ** j) * math.comb(k, j) * ((k - j) ** length) for j in range(k + 1))
        no_consec += f[domain_size][k] * surj
    total = domain_size ** length
    return (total - no_consec) / float(total)


def test_exact_arr_prime5_is_sorted_h0_combinatorics():
    """
    Verifies `arr_prime5` `is_sorted` uses exact with-replacement non-decreasing
    stars-and-bars combinatorics comb(29, 5) / 25^5 = 118755 / 9765625 (NOT 1/120).
    """
    expected = math.comb(25 + 5 - 1, 5) / float(25 ** 5)
    assert expected == pytest.approx(118755 / 9765625, rel=1e-12)
    assert expected == pytest.approx(0.012160512, abs=1e-12)

    actual = _exact_is_sorted_null_prob("arr_prime5", 25, 5)
    assert actual == pytest.approx(expected, rel=1e-12)
    assert abs(actual - (1.0 / 120.0)) > 0.003

    # Verify general non-decreasing and bidirectional formulas against brute-force enumeration
    for v_size, exp_len in [(4, 3), (5, 4), (6, 4)]:
        all_seqs = list(itertools.product(range(v_size), repeat=exp_len))
        bf_asc = sum(1 for seq in all_seqs if list(seq) == sorted(seq)) / len(all_seqs)
        bf_mono = sum(
            1 for seq in all_seqs if list(seq) == sorted(seq) or list(seq) == sorted(seq, reverse=True)
        ) / len(all_seqs)
        assert _exact_is_sorted_null_prob("arr_prime5", v_size, exp_len) == pytest.approx(bf_asc, rel=1e-12)
        assert _exact_is_sorted_null_prob("arr_int5", v_size, exp_len) == pytest.approx(bf_asc, rel=1e-12)
        assert _exact_is_sorted_null_prob("arr_int_big5", v_size, exp_len) == pytest.approx(bf_mono, rel=1e-12)


def test_exact_arr_int5_has_consecutive_h0_combinatorics():
    """
    Verifies `arr_int5` `has_consecutive` exact H0 = 0.1810590690 (NOT legacy 0.1869)
    against both an independent DP + inclusion-exclusion calculator and brute force.
    """
    # Exact Stirling + Kaplansky value for N=100, L=5
    actual = _exact_has_consec_null_prob("arr_int5", v_size=100, exp_len=5)
    dp_val = _dp_has_consecutive_prob(100, 5)
    exact_rational = 1810590690 / 10000000000

    assert actual == pytest.approx(exact_rational, abs=1e-12)
    assert actual == pytest.approx(dp_val, abs=1e-12)
    assert actual == pytest.approx(0.1810590690, abs=1e-10)
    assert abs(actual - 0.1869) > 0.005

    # Cross-check Stirling helper on known S(5, k) = [0, 1, 15, 25, 10, 1]
    assert [stirling_second_kind(5, k) for k in range(6)] == [0, 1, 15, 25, 10, 1]

    # Brute-force cross-check directly against compute_probe_traits("arr_int5", ...)
    for n, length in [(6, 4), (7, 4), (5, 5)]:
        seqs = list(itertools.product(range(1, n + 1), repeat=length))
        bf_prob = sum(
            1 for seq in seqs if compute_probe_traits("arr_int5", [str(x) for x in seq])["has_consecutive"]
        ) / len(seqs)
        assert exact_has_consecutive_int_prob(n, length) == pytest.approx(bf_prob, abs=1e-12)
        assert _dp_has_consecutive_prob(n, length) == pytest.approx(bf_prob, abs=1e-12)


def test_exact_arr_int_big5_has_consecutive_and_has_dup_combinatorics():
    """Verifies exactly 24 consecutive-digit integers exist in [1000, 99999] and H0 matches."""
    consec_count = 0
    for val in range(1000, 100000):
        s = str(val)
        diffs = [int(s[i + 1]) - int(s[i]) for i in range(len(s) - 1)]
        if all(d == 1 for d in diffs) or all(d == -1 for d in diffs):
            consec_count += 1
    assert consec_count == 24

    expected = 1.0 - (1.0 - 24.0 / 99000.0) ** 5
    assert _exact_has_consec_null_prob("arr_int_big5") == pytest.approx(expected, rel=1e-12)

    # arr_coin10 streak probability = 1022 / 1024
    assert _exact_has_dup_null_prob("arr_coin10", 2, 10) == pytest.approx(1022.0 / 1024.0, rel=1e-12)


def test_single_source_formula_identities_and_doc_ui_sync():
    """
    Guards single-source constants, Fitness formula identity, doc/UI synchronization,
    and absence of retired mathematical fallacies across READMEs and methodology UI.
    """
    assert DEFAULT_BETA == pytest.approx(0.25)
    assert DEFAULT_POSITIONAL_LAMBDA == pytest.approx(0.5)
    assert FITNESS_SIGMOID_SCALE == pytest.approx(2.5)
    assert BIG5_EXACT_BETA == pytest.approx(0.02)
    assert CALIBRATION_WEIGHT_MIN == pytest.approx(0.15)
    assert CALIBRATION_WEIGHT_MAX == pytest.approx(1.50)
    assert REF_VAR_SCALE == pytest.approx(0.5)
    assert CALIBRATION_OBJECTIVE_WEIGHTS == {
        "core": 0.55,
        "all": 0.30,
        "single": 0.15,
        "l2_prior": 0.01,
    }

    # Fitness formula identity: sigmoid(2.5 * sum(w_k * d_k) / sum(w_k))
    diffs = [0.8, -0.2, 1.4, 0.5]
    weights = [1.0, 1.0, 0.5, 0.25]
    mean_d = sum(d * w for d, w in zip(diffs, weights)) / sum(weights)
    assert compute_independent_fitness(diffs, weights) == pytest.approx(
        sigmoid(2.5 * mean_d), rel=1e-12
    )

    readme_en = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    readme_cn = (REPO_ROOT / "README_CN.md").read_text(encoding="utf-8")
    index_html = (REPO_ROOT / "web/static/index.html").read_text(encoding="utf-8")
    meth_js = (REPO_ROOT / "web/static/methodology_i18n.js").read_text(encoding="utf-8")
    app_js = (REPO_ROOT / "web/static/app.js").read_text(encoding="utf-8")

    # README EN & CN must both reflect beta = 0.25, [0.15, 1.50], and 0.1810590690
    for doc_name, text in [("README.md", readme_en), ("README_CN.md", readme_cn)]:
        assert "0.25" in text, f"{doc_name} missing beta=0.25"
        assert "0.15, 1.50" in text, f"{doc_name} missing calibration weight bounds [0.15, 1.50]"
        assert "0.1810590690" in text, f"{doc_name} missing exact arr_int5 H0"
        assert "Jeffreys" not in text, f"{doc_name} still references retired Jeffreys prior"
        assert "\\alpha = 0.5" not in text, f"{doc_name} still references retired alpha=0.5"
        assert "1-sigma" not in text and "2-sigma" not in text, f"{doc_name} mislabels percentiles as sigma"

    # Retired mathematical fallacies must NEVER reappear in UI or docs
    banned_patterns = [
        "affine hyperplane of codimension",
        "Lebesgue measure zero",
        "well-ordering of",
        "仿射超平面",
        "勒贝格测度为零",
        "的良序性",
        "Student-t 临界值",
        "Student-t log-odds",
    ]
    for name, text in [
        ("README.md", readme_en),
        ("README_CN.md", readme_cn),
        ("index.html", index_html),
        ("methodology_i18n.js", meth_js),
        ("app.js", app_js),
    ]:
        for pat in banned_patterns:
            assert pat not in text, f"Retired math error '{pat}' found in {name}"

    # Verify all #tab-theory data-i18n keys exist in methodology_i18n.js (both zh & en)
    m_theory = re.search(
        r"<!-- ==================== TAB 2: METHODOLOGY.*?<!-- ==================== TAB 3:",
        index_html,
        re.S,
    )
    assert m_theory is not None
    html_keys = set(re.findall(r'data-i18n="([^"]+)"', m_theory.group(0)))
    assert len(html_keys) >= 100

    # Split methodology_i18n.js into zh and en blocks
    zh_block = meth_js.split("\n  en: {", 1)[0]
    en_block = meth_js.split("\n  en: {", 1)[1]
    for key in html_keys:
        assert f"{key}:" in zh_block, f"Missing ZH key '{key}' in methodology_i18n.js"
        assert f"{key}:" in en_block, f"Missing EN key '{key}' in methodology_i18n.js"

    # Zero Chinese characters in EN methodology block
    assert not re.search(r"[\u4e00-\u9fff]", en_block), "Chinese character leaked into EN methodology_i18n.js"


def test_block_bootstrap_modes_and_within_array_correlation():
    """
    Verifies all three block-bootstrap operating regimes and checks that correlated
    within-array shifts produce strictly larger cluster variance than identical rounds.
    """
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        db = Database(path)
        seed_database(db, samples_per_probe=30)
        evaluator = LikelihoodEvaluator(db)

        # Mode 1: Single submission -> explicit decision_single_round_fallback
        res_1 = evaluator.evaluate(
            [{"probe_id": "arr_int5", "raw_text": "[27, 83, 5, 61, 44]"}],
            n_boot=200,
        )
        st1 = res_1["model_statistics"][res_1["top_model"]]
        assert st1["bootstrap_unit"] == "decision_single_round_fallback"
        assert st1["n_blocks"] == 1

        # Mode 2: Multi-probe single-round -> submission_block
        res_3 = evaluator.evaluate(
            [
                {"probe_id": "arr_int5", "raw_text": "[27, 83, 5, 61, 44]"},
                {"probe_id": "arr_prime5", "raw_text": "[11, 23, 47, 71, 89]"},
                {"probe_id": "arr_letter5", "raw_text": '["K", "W", "B", "R", "M"]'},
            ],
            n_boot=200,
        )
        st3 = res_3["model_statistics"][res_3["top_model"]]
        assert st3["bootstrap_unit"] == "submission_block"
        assert st3["n_blocks"] == 3

        # Mode 3: Multi-round per probe -> stratified_submission_block
        sub_strong = {"probe_id": "arr_int5", "raw_text": "[27, 83, 5, 61, 44]"}
        sub_weak = {"probe_id": "arr_int5", "raw_text": "[1, 2, 3, 4, 5]"}

        res_same = evaluator.evaluate([sub_strong] * 4, n_boot=400)
        res_contrast = evaluator.evaluate([sub_strong, sub_strong, sub_weak, sub_weak], n_boot=400)

        st_same = res_same["model_statistics"]["Grok-4.7"]
        st_contrast = res_contrast["model_statistics"]["Grok-4.7"]
        assert st_same["bootstrap_unit"] == "stratified_submission_block"
        assert st_contrast["bootstrap_unit"] == "stratified_submission_block"
        assert st_same["n_blocks"] == 4
        assert st_contrast["n_blocks"] == 4

        # Between-round correlation contrast must strictly increase cluster obs_var & CI span
        assert st_same["obs_var"] == pytest.approx(0.0, abs=1e-9)
        assert st_contrast["obs_var"] > 0.05
        span_same = res_same["confidence_intervals_95"]["Grok-4.7"][1] - res_same["confidence_intervals_95"]["Grok-4.7"][0]
        span_contrast = res_contrast["confidence_intervals_95"]["Grok-4.7"][1] - res_contrast["confidence_intervals_95"]["Grok-4.7"][0]
        assert span_contrast > span_same
    finally:
        for suffix in ("", "-wal", "-shm"):
            p = path + suffix
            if os.path.exists(p):
                os.remove(p)


def test_discrete_tie_breaking_is_deterministic_total_order():
    """
    Verifies Proposition 1 directly: exact ties on discrete count lattices have
    strictly positive probability and are broken deterministically regardless of
    input model order.
    """
    parsed = [
        {
            "probe_id": "arr_int5",
            "parsed_tokens": ["17", "42", "64", "8", "91"],
            "traits": {"has_duplicates": False, "is_sorted": False, "has_consecutive": False},
            "element_vocab_size": 100,
            "expected_length": 5,
        }
    ]
    tied_lls = [{"ModelZ": -18.5, "ModelA": -18.5, "ModelM": -18.5}]
    raw_post = {"ModelZ": 1 / 3, "ModelA": 1 / 3, "ModelM": 1 / 3}

    r1 = compute_robust_attribution(parsed, raw_post, ["ModelZ", "ModelM", "ModelA"], tied_lls)
    r2 = compute_robust_attribution(parsed, raw_post, ["ModelA", "ModelZ", "ModelM"], tied_lls)

    assert r1["top_model"] == "ModelA"
    assert r2["top_model"] == "ModelA"
    assert [row["model"] for row in r1["model_breakdown"]] == ["ModelA", "ModelM", "ModelZ"]
    assert [row["model"] for row in r2["model_breakdown"]] == ["ModelA", "ModelM", "ModelZ"]
    assert all(row["delta_ll"] == 0.0 for row in r1["model_breakdown"])


def test_unified_collector_dry_run_cli():
    """Smoke-tests scripts/collect.py --dry-run --json without network or DB mutation."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_db = os.path.join(tmp_dir, "should_not_be_created.db")
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "collect.py"),
                "--db",
                tmp_db,
                "--models",
                "Grok-4.7,GPT-5.6-Luna",
                "--probes",
                "core",
                "--target-per-probe",
                "5",
                "--dry-run",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr: {proc.stderr}"
        payload = json.loads(proc.stdout)
        assert payload["dry_run"] is True
        assert payload["planned_tasks"] == 50
        assert payload["by_model"] == {"Grok-4.7": 25, "GPT-5.6-Luna": 25}
        assert not os.path.exists(tmp_db), "dry-run must never create or write DB file"


def test_no_host_path_leaks_in_tracked_files():
    """Machine guard ensuring zero personal workstation paths are committed in git."""
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    leak_re = re.compile(
        "("
        + "/" + "home/[A-Za-z0-9_.-]+/"
        + "|/" + "Users/[A-Za-z0-9_.-]+/"
        + "|C:\\\\" + "Users\\\\[A-Za-z0-9_.-]+"
        + "|ALLFile" + "Dir"
        + ")"
    )
    leaks = []
    for rel_path in proc.stdout.splitlines():
        if rel_path in ("statllm.db", "tests/test_math_invariants.py", ".github/workflows/ci.yml"):
            continue
        full = REPO_ROOT / rel_path
        if not full.is_file():
            continue
        try:
            content = full.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(content.splitlines(), 1):
            if leak_re.search(line):
                leaks.append(f"{rel_path}:{lineno}: {line.strip()[:100]}")
    assert not leaks, "Host path leaks detected:\n" + "\n".join(leaks)


def test_version_parity_across_package_and_deploy_configs():
    """Ensures package version stays in lockstep across pyproject.toml, statllm, compose, and deploy files."""
    import tomllib
    import statllm

    pyproject_ver = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    pkg_ver = statllm.__version__
    assert pyproject_ver == pkg_ver, f"pyproject.toml ({pyproject_ver}) != statllm.__version__ ({pkg_ver})"

    tag = f"v{pkg_ver}"
    compose_txt = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert f"ghcr.io/mcocdaa/statllm:{tag}" in compose_txt, f"docker-compose.yml missing image tag {tag}"

    env_example = (REPO_ROOT / "deploy/.env.example").read_text(encoding="utf-8")
    assert f"TAG={tag}" in env_example, f"deploy/.env.example missing TAG={tag}"

    init_sh = (REPO_ROOT / "deploy/init.sh").read_text(encoding="utf-8")
    assert f'TAG="${{TAG:-{tag}}}"' in init_sh, f"deploy/init.sh missing default TAG {tag}"

    deploy_readme = (REPO_ROOT / "deploy/README.md").read_text(encoding="utf-8")
    assert f"TAG={tag} ./init.sh" in deploy_readme, f"deploy/README.md missing TAG={tag} example"
