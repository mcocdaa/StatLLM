# Statistical Methodology & Empirical Data Contract

> Status: active | Authority: mixed (Part I user-approved; Part II ai-derived)

## Part I — User Design & Binding Anchors (`Authority: user-approved`)

*Persistent owner intent. Cross-session invariant: never silently overwrite, dilute, or drop. Changes require surfacing tradeoffs, owner approval, and a clear git commit trail.*

- **Purpose & Boundary**: Defines the mathematical single-source-of-truth invariants and empirical dataset governance rules for StatLLM's discrete statistical fingerprinting engine.
- **Binding Decisions**:
  1. **Zero-Synthetic Empirical Database (`statllm.db`)**: Every benchmark observation stored in `statllm.db` must originate 100% from real physical LLM API calls (currently 13 active flagship models, 6,578 authentic samples across baseline and multi-axis perturbed prompts at $T \in [0.40, 1.10]$, plus 2 legacy models retained in `archived_models` / `archived_samples`). Routine refactors, unit tests, CLI smoke checks, and Playwright audits must NEVER modify `statllm.db` and must operate on isolated temporary databases (verifying `sha256sum statllm.db` invariance).
  2. **Mathematical Single Source of Truth**:
     - Element-level probability constants ($\beta = 0.25$, $\lambda = 0.50$, $\beta_{\text{ex}} = 0.02$, sigmoid scale $2.5$) and exact with-replacement combinatorial $H_0$ probabilities are defined solely in `statllm/likelihood.py`.
     - LOO-CV calibration bounds ($w_p \in [0.15, 1.50]$) and the 4-term composite calibration objective (`core: 0.55`, `all: 0.30`, `single: 0.15`, `l2_prior: 0.01`) are defined solely in `statllm/pooling.py`.
     - Probe-stratified submission-level block Bootstrap ($B = 800$) and the finite-reference variance floor heuristic ($\sigma_{\text{ref}, p, k}^2 = 0.5 / \max(3, N_{\text{ref}, p, k})$) are defined solely in `statllm/uncertainty.py`.
  3. **Exact Element-Level Probability Conservation**: Every element-level predictive distribution strictly satisfies $\sum_{x \in \mathcal{X}_q} P(x) = 1$, including the 3-level chain-rule factorization for `arr_int_big5` ($99{,}000$ states), strict 2,205-state CVC mixture for `arr_pseudo_cvc5`, and 120-state $S_5$ simplex for `arr_perm5`. Zero-sample models fall back cleanly to uniform $1/|\mathcal{X}_q|$.
  4. **Composite Pseudo-Log-Likelihood & Acyclic Scalar Pooling**: Because structural traits (`has_duplicates`, `is_sorted`, `has_consecutive`) are deterministic functions of sequence $X$, summing token and weighted trait log-probabilities forms a composite pseudo-log-likelihood (except `arr_perm5`, which is exact on $S_5$). Cross-probe evidence aggregates via model-independent scalar log-linear pooling $\widetilde{\mathcal{LL}}(M_k) = \sum_r w_{p(r)} \mathcal{LL}_r(M_k)$ with deterministic lexicographic tie-breaking, guaranteeing an acyclic total preorder and $\Delta\widetilde{\mathcal{LL}} \le 0$.
  5. **Dual-Baseline Open-World OOD & Neutral-Subspace 2D PCA**: Attribution always reports both open-world Independent Fitness against exact combinatorial $H_0$ and specificity against the empirical equal-mixture generic-LLM background $H_{\text{pop}}$. 2D PCA projects user submissions strictly onto observed neutral subspaces without circular posterior imputation or shrinkage; exploratory-only submissions return `user_point = None` with an explicit notice.
  6. **Mandatory Doc/UI/Test Sync**: Any formula or constant change must update `web/static/methodology_i18n.js`, `README.md`, `README_CN.md`, and `tests/test_math_invariants.py` in the same commit.
- **Rejected Alternatives**:
  - Jeffreys prior ($\alpha = 0.5$) or parametric Student-t log-odds confidence intervals.
  - Pairwise majority tournament aggregation (susceptible to Condorcet cycles).
  - Circular posterior shrinkage in 2D PCA projection.
  - Naive $1/\sqrt{n}$ CI contraction forecasts that ignore finite reference-DB variance floors.

## Part II — AI-Derived Implementation (`Authority: ai-derived`)

*Replaceable implementation layer serving Part I. Refactor or replace freely whenever a cleaner structure serves Part I better.*

### Module-to-Formula Ownership

| Domain | Canonical Code Owner | Key Contracts & Constants | Primary Guard Test |
| --- | --- | --- | --- |
| Element likelihood & exact $H_0$ | `statllm/likelihood.py` | `DEFAULT_BETA=0.25`, `DEFAULT_POSITIONAL_LAMBDA=0.5`, `BIG5_EXACT_BETA=0.02`, `FITNESS_SIGMOID_SCALE=2.5`, exact `arr_prime5` $\binom{29}{5}/25^5$, exact `arr_int5` Stirling/Kaplansky `0.1810590690` | `tests/test_engine.py`, `tests/test_math_invariants.py` |
| Scalar pooling & OOD | `statllm/pooling.py` | `CALIBRATION_WEIGHT_MIN=0.15`, `CALIBRATION_WEIGHT_MAX=1.50`, `CALIBRATION_OBJECTIVE_WEIGHTS`, dual $H_0 + H_{\text{pop}}$ thresholds | `tests/test_engine.py`, `tests/test_math_invariants.py` |
| Block Bootstrap & advisory | `statllm/uncertainty.py` | Deterministically seeded $B=800$ (`stratified_submission_block` / `submission_block` / `decision_single_round_fallback`), `REF_VAR_SCALE=0.5`, percentile `[2.5%, 16%, 84%, 97.5%]` CIs | `tests/test_engine.py`, `tests/test_math_invariants.py` |
| Neutral-subspace 2D PCA | `statllm/cluster.py` | Equal-norm Hellinger probe blocks ($1/\sqrt{P}$) over 5 core probes (`Q1–Q5`), bootstrap centroid clouds (`n=35`), zero circularity | `tests/test_cluster.py` |
| Pairwise LOO matrix & MDI | `statllm/matrix.py` | Weight-aware LOO subtraction, 2-class $K$-invariant `pairwise_mdi_2class`, empirical `[p025, p05, p25, p50, p75, p95, p975]` quantiles | `tests/test_matrix.py` |

### Probe Battery & Exact Valid Cardinalities

- **Core Tier A/B (`PROBES`, 5 probes)**: `arr_pseudo_cvc5` ($2{,}205$), `arr_int5` ($100$), `arr_letter5` ($26$), `arr_int_big5` ($99{,}000$), `arr_prime5` ($25$).
- **Extended (`ALL_PROBES`, +7 probes)**: `arr_dice6` ($6$), `arr_color5` ($7$), `arr_perm5` ($5$, 120 $S_5$ states), `arr_grid_walk6` ($4$), `arr_coin10` ($2$), `arr_bit8` ($2$), `arr_rps5` ($3$).

### Verification & Read-Only DB Check

```bash
# Full mathematical & governance invariant suite (isolated temp DBs only)
./.venv/bin/pytest -v tests/

# Read-only empirical database integrity check
sha256sum statllm.db
./.venv/bin/python -c "
import sqlite3
conn = sqlite3.connect('file:statllm.db?mode=ro', uri=True)
assert conn.execute('PRAGMA quick_check;').fetchall() == [('ok',)]
print('samples:', conn.execute('SELECT COUNT(*) FROM samples').fetchone()[0],
      'models:', conn.execute('SELECT COUNT(*) FROM models').fetchone()[0])
"
```
