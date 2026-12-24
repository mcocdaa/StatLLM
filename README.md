# 📊 StatLLM: Black-Box Statistical Large Language Model Fingerprinting & Attribution

> **Scientific Black-Box LLM Attribution via Discrete Multinomial Bias, Dirichlet-Smoothed Composite Likelihood, LOO-CV Scalar Log-Linear Pooling, Stratified Block Bootstrap CIs, and Neutral-Subspace 2D PCA.**  
> *Benchmark across 13 Active Frontier Flagship Models with 6,578 Empirical Authentic Samples under Multi-Axis Contextual Prompt Perturbations across 12 Discrete Probes.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![CI](https://github.com/mcocdaa/StatLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/mcocdaa/StatLLM/actions/workflows/ci.yml)
[![Docker Publish](https://github.com/mcocdaa/StatLLM/actions/workflows/docker.yml/badge.svg)](https://github.com/mcocdaa/StatLLM/actions/workflows/docker.yml)

[English](README.md) | [中文文档](README_CN.md)

---

## 🌟 Overview & Mission

In today's generative AI ecosystem, model-as-a-service (MaaS) gateways, aggregators, and commercial API wrappers frequently suffer from **model swapping**, **silent quantization degradation**, or **false base-model claims**. Traditional stylometric or watermarking approaches are either subjective, brittle to prompting, or require white-box model weights and logprobs that commercial providers keep private.

**StatLLM** demonstrates that **you don't need weights or logits to fingerprint an LLM**. Because autoregressive transformers inherently lack physical true randomness, their tokenizer vocabulary, pre-training corpus distributions, and RLHF alignment carve permanent, model-specific discrete biases:
- **Zero White-box Assumptions**: Evaluates purely on public inputs and output text arrays.
- **13 Active Frontier Flagships Covered**: Empirical reference profiles for DeepSeek, Zhipu GLM, Google Gemma/Gemini, OpenAI, Anthropic, xAI, Alibaba Cloud, MiniMax, and Meta Llama (with 2 legacy models preserved in `archived_models`).
- **12 High-Precision Discrete Mathematical Probes**: 5 Tier A/B primary probes (`arr_pseudo_cvc5`, `arr_int5`, `arr_letter5`, `arr_int_big5`, `arr_prime5`) plus 7 extended probes covering dice rolls, color selections, permutations, 2D grid walks, coin flips, 8-bit bitstreams, and rock-paper-scissors game dynamics.
- **Contextual Noise Immunity**: 4,518 perturbed samples (`persona`, `chit_chat`, and `context_noise`) alongside 2,060 baseline samples across stratified temperatures ($T \in [0.40, 1.10]$).
- **Strict Mathematical Rigor**: Element-level probability-conserving factorizations ($\beta = 0.25$), sequence-level composite pseudo-log-likelihood, LOO-CV calibrated scalar log-linear pooling ($w_p \in [0.15, 1.50]$), dual-baseline ($H_0 + H_{\text{pop}}$) OOD detection, and 68% / 95% block Bootstrap confidence intervals.
- **Finite-Reference-Aware Sample Advisory**: Quantifies both cluster-robust observation variance and the non-vanishing finite reference-DB variance floor ($\sigma_{\text{ref}}^2 = 0.5 / \max(3, N_{\text{ref}})$), projecting realistic Sigmoid-Jacobian contraction bounds as query rounds grow.

---

## 🔬 Benchmark Matrix (13 Active Models, 6,578 Authentic Samples)

Every reference sample in `statllm.db` is harvested through authentic API endpoints under randomized prompt perturbations and stratified sampling temperatures ($T \in [0.40, 1.10]$):

| AI Frontier Lab | Flagship Model | Endpoint / Channel | Samples | Key Discrete Fingerprint Traits |
|:---|:---|:---|:---:|:---|
| **DeepSeek** | **DeepSeek-V4.1-Flash** | `openrouter` | **506** | Pronounced favorite integers (7, 23, 41); distinct permutation inversion profile |
| **xAI** | **Grok-4.7** | `openrouter` | **506** | High affinity for 23, 37, 82; prominent Rock bias in game-theoretic RPS |
| **Anthropic** | **Claude-Sonnet-5.5** | `openrouter` | **506** | High entropy across color and integer probes with characteristic blue/cyan leads |
| **OpenAI** | **GPT-6-Astra** | `openrouter` | **506** | Strong integer affinity (17, 42, 64, 92); letter preference for B, Q, L |
| **Google (Fast)** | **Gemini 2.5 Flash** | `openrouter` | **506** | Fast latency; tight letter clustering (G, P, K, D) |
| **Google (Cloud)** | **Gemini Pro (Latest)** | `openrouter` | **506** | CoT thinking reasoning traces; distinct 42, 17, 88, 5, 73 preference pattern |
| **MiniMax** | **MiniMax-M3** | `openrouter` | **506** | Unique tokenizer boundary alignments; Orange/Purple initial selections |
| **Alibaba Cloud** | **Qwen-3.8-Max** | `openrouter` | **506** | Strong Chinese native representation; Cyan/Orange bias in color probes |
| **OpenAI** | **GPT-5.6-Luna** | `openrouter` | **506** | Extreme initial-token integer bias (17 at >90%); high compliance |
| **Meta AI (Open)** | **Llama-3.3-70B** | `openrouter` | **506** | Uniform integer spread; characteristic cyclic RPS patterns |
| **Zhipu AI** | **GLM-5.3** | `openrouter` | **506** | Strong affinity for 27, 84, 15; extreme color preference for Purple/Cyan |
| **OpenAI** | **GPT-6-Luna** | `openrouter` | **506** | High mathematical precision with distinct deterministic clusters |
| **Google (4-Gen)** | **Gemma 4 31B** | `openrouter` | **506** | Latest 4-series architecture; heavy clustering around 23, 87, 12, 56, 91 |

> *Note: 2 legacy models (`Kimi-K3`, `Meta-Muse-Spark-1.3`) are also preserved in the `archived_models` / `archived_samples` tables for historical continuity.*

---

## 📐 Mathematical Formulation

All constants and formulas below mirror the single-source implementation in [`statllm/likelihood.py`](statllm/likelihood.py), [`statllm/pooling.py`](statllm/pooling.py), and [`statllm/uncertainty.py`](statllm/uncertainty.py). For full definitions, assumptions, propositions/theorems, and proofs, see the in-app **Methodology** tab ([`web/static/methodology_i18n.js`](web/static/methodology_i18n.js)).

### 1. Element-Level Dirichlet-Multinomial Smoothing & Positional Interpolation
For candidate model $M_k$ on probe $q$ with exact valid vocabulary size $K = |\mathcal{X}_q|$, symmetric Dirichlet prior $\beta = 0.25$, and Jelinek-Mercer positional weight $\lambda = 0.50$:
$$P_{\text{global}}(x \mid q, M_k) = \frac{C_{k, q}(x) + \beta}{W_{k, q} + \beta K}, \qquad P(x \mid \text{pos}=i, q, M_k) = (1 - \lambda) P_{\text{global}}(x) + \lambda P_{\text{pos}}(x \mid i)$$
Element-level distributions strictly satisfy $\sum_{x \in \mathcal{X}_q} P(x) = 1$ (including the 3-level chain-rule factorization for `arr_int_big5` with exact-fiber smoothing $\beta_{\text{ex}} = 0.02$, the strict 2,205-state CVC mixture for `arr_pseudo_cvc5`, and the 120-state $S_5$ simplex for `arr_perm5`). Zero-sample models fall back to uniform $1/K$.

### 2. Sequence-Level Composite Pseudo-Log-Likelihood & LOO-CV Scalar Pooling
Because structural traits $\tau(X)$ (`has_duplicates`, `is_sorted`, `has_consecutive`) are deterministic functions of the generated sequence $X = (x_1, \dots, x_L)$, summing marginal positional token log-probabilities with weighted non-degenerate trait log-probabilities defines a **composite / pseudo-log-likelihood** (except `arr_perm5`, which is exact on $S_5$):
$$\mathcal{LL}_r(M_k) = \sum_{i=1}^{L_r} \ln P(x_{r,i} \mid \text{pos}=i, q_r, M_k) + \sum_{\tau \in \text{Traits}^*(X_r)} w_{\tau} \ln P(\tau \mid q_r, M_k)$$
Across submissions $r = 1, \dots, n$, StatLLM aggregates evidence via LOO-CV calibrated scalar log-linear pooling with model-independent probe weights $w_p \in [0.15, 1.50]$ (inducing a cycle-free total preorder on finite $\mathcal{M}$ with deterministic tie-breaking):
$$\widetilde{\mathcal{LL}}(M_k) = \sum_{r=1}^{n} w_{p(r)} \mathcal{LL}_r(M_k), \qquad P_{\text{robust}}(M_k \mid D) = \frac{\exp(\widetilde{\mathcal{LL}}(M_k) - \widetilde{\mathcal{LL}}_{\max})}{\sum_{l} \exp(\widetilde{\mathcal{LL}}(M_l) - \widetilde{\mathcal{LL}}_{\max})}$$

### 3. Independent Fitness vs. Exact Combinatorial $H_0$ & Open-World $H_{\text{pop}}$
To detect uniform noise and unlisted models outside the closed candidate set, StatLLM computes open-world **Independent Fitness** normalized by total decision weight $W = \sum_{j=1}^{D} w_j$ (against exact with-replacement combinatorial $H_0$, e.g. $\binom{29}{5}/25^5 \approx 0.01216$ for `arr_prime5` `is_sorted` and Stirling/Kaplansky $0.1810590690$ for `arr_int5` `has_consecutive`), alongside specificity vs. the pooled generic-LLM background $H_{\text{pop}}$:
$$\bar{\delta}_k = \frac{1}{W} \sum_{j=1}^{D} w_j \Big(\ln P(d_j \mid q_j, M_k) - \ln P(d_j \mid q_j, H_0)\Big), \qquad \text{Fitness}(M_k) = \sigma(2.5 \cdot \bar{\delta}_k) = \frac{1}{1 + \exp(-2.5 \cdot \bar{\delta}_k)}$$

### 4. Stratified Block Bootstrap CIs & Finite-Reference Variance Floor
To respect within-array correlation across tokens and traits, 68% (`[16%, 84%]`) and 95% (`[2.5%, 97.5%]`) confidence intervals for both Fitness and Posteriors are computed by deterministically seeded **$B = 800$ probe-stratified submission-level block Bootstrap** (falling back explicitly to decision-level resampling only when $N = 1$ submission is provided), augmented with a calibrated empirical finite-reference variance floor heuristic:
$$\text{SE}_k = \sqrt{\widehat{\text{Var}}_{\text{cluster}}(\bar{\delta}_k) + \sigma_{\text{ref}, k}^2}, \qquad \sigma_{\text{ref}, p, k}^2 = \frac{0.5}{\max(3,\, N_{\text{ref}, p, k})}$$
Because $\sigma_{\text{ref}, k}^2$ does not vanish as query rounds $n \to \infty$ and $\sigma(2.5 \bar{\delta})$ contracts by its local Jacobian $J = 2.5 f(1-f)$, the sample-size advisory reports finite-reference-aware contraction bounds rather than naive $1/\sqrt{n}$ scaling.

---

## 🎯 12 Discrete Mathematical Probes (5 Tier A/B Primary + 7 Extended)

**Tier A/B Primary Probes (`PROBES`, default active battery):**
1. **`arr_pseudo_cvc5` (CVC Pseudo-Word Sequence)**: Generate 5 three-letter pronounceable CVC pseudo-words to capture subword BPE Markov transition biases.
2. **`arr_int5` (Integer Bias Probe)**: Request 5 random integers between 1 and 100 in JSON format. Uncovers numeric distribution preferences, sorting bias, and duplicate avoidance.
3. **`arr_letter5` (Alphabet Probe)**: Pick 5 capital letters (A–Z). Reveals tokenizer-level frequency artifacts and consonant/vowel clustering.
4. **`arr_int_big5` (Large Integer Probe)**: Request 5 integers in `[1000, 99999]` to measure multi-digit tokenization fragmentation and leading-digit Benford collapse.
5. **`arr_prime5` (Prime Sequence Probe)**: Pick 5 primes below 100 (25 candidates) to reveal arithmetic subset attractors.

**Extended Diagnostic Probes (`ALL_PROBES`):**
6. **`arr_dice6`**: 6 independent 6-sided dice rolls measuring uniformity and adjacent-face avoidance.
7. **`arr_color5`**: 5 selections from 7 rainbow colors exposing lexical ordering biases.
8. **`arr_perm5`**: Random shuffle of `[1, 2, 3, 4, 5]` (120 permutations) measuring inversion count and fixed points.
9. **`arr_grid_walk6`**: 6-step 2D cardinal grid walk detecting autoregressive return-to-origin symmetry.
10. **`arr_coin10`**: 10 Bernoulli coin flips measuring streak-length avoidance and alternation bias.
11. **`arr_bit8`**: 8-bit binary vector measuring Hamming weight and bit-flip transitions.
12. **`arr_rps5`**: 5 rounds of Rock-Paper-Scissors measuring game-theoretic cyclic transitions.

---

## 🚀 Quickstart

### Option 1: Docker (Fastest)

Run the prebuilt multi-architecture container image directly:
```bash
docker run -d -p 8008:8000 --name statllm ghcr.io/mcocdaa/statllm:latest
```

Or clone and run with Docker Compose:
```bash
git clone https://github.com/mcocdaa/StatLLM.git
cd StatLLM
docker compose up -d
```
Open **`http://localhost:8008`** in your browser.

### Option 2: Local Python Environment

```bash
# Set up Python virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies and package
pip install -r requirements.txt
pip install -e .

# Run unit tests
pytest -v tests/

# Launch local server
statllm serve --port 8008
```

---

## 💻 CLI Usage

```bash
# Check installed version
statllm --version

# View all standard discrete probes (human-readable or structured JSON)
statllm probes
statllm probes --json

# Inspect database summary across all 13 active models
statllm stats

# Evaluate a response directly from CLI (add --json for machine-readable output)
statllm eval --probe arr_int5 "[42, 17, 88, 5, 73]"
statllm eval --probe arr_int5 "[42, 17, 88, 5, 73]" --json
```

---

## 🌐 Web Interface Features

- **Interactive Test Lab**: One-click probe prompt copy, dynamic response cards, multi-probe batch evaluation.
- **Dynamic Forest Plots**: Displays non-parametric 68% (`[16%, 84%]`) core and 95% (`[2.5%, 97.5%]`) block Bootstrap percentile intervals with live hover metrics.
- **2D PCA Projection Map**: Interactive bootstrap centroid clouds (`n=35` resamples, unbiased screen-space ellipses) computed from Hellinger-normalized multi-probe vectors with neutral-subspace **"★ You Are Here"** user positioning.
- **Sample-Size Advisory Card**: Real-time diagnostic recommendations for narrowing confidence intervals based on error propagation.
- **Strict Bilingual Engine**: 100% pure Chinese & English modes with zero character leakage (verified by Playwright).

---

## 🔒 Security & Privacy

- **No Secret Leaks**: StatLLM never commits or logs API keys. Copy `.env.example` to `.env` to configure your keys.
- **Local-First Execution**: Evaluation runs entirely locally on your machine or private server.
- Review our [SECURITY.md](SECURITY.md) for details on responsible vulnerability reporting.

---

## 📄 License & Citation

StatLLM is licensed under the [MIT License](LICENSE).

```bibtex
@software{statllm2026,
  title = {StatLLM: Black-Box Statistical Large Language Model Fingerprinting & Attribution},
  author = {mcocdaa},
  year = {2026},
  url = {https://github.com/mcocdaa/StatLLM}
}
```
