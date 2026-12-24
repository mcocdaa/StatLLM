# Architecture & Runtime Boundaries

> Status: active | Authority: mixed (Part I user-approved; Part II ai-derived)

## Part I — User Design & Binding Anchors (`Authority: user-approved`)

*Persistent owner intent. Cross-session invariant: never silently overwrite, dilute, or drop. Changes require surfacing tradeoffs, owner approval, and a clear git commit trail.*

- **Purpose & Boundary**: StatLLM is a black-box statistical LLM fingerprinting and model attribution framework operating solely on public prompts and parsed discrete array responses. It assumes zero access to model weights, logits, or logprobs and runs local-first without external inference services.
- **Binding Decisions**:
  1. **Core / Presentation / Operations Boundary**: Statistical inference, database aggregation, and archive verification live in `statllm/`; HTTP routing and the static bilingual WebUI live in `web/`; empirical API collection, offline calibration, and Playwright auditing live in `scripts/`.
  2. **Programmatic-First Interfaces & DB Write Safety**: The CLI (`statllm`) and HTTP API (`web/app.py`) expose structured JSON over the same `LikelihoodEvaluator` and `Database` contracts. Synthetic seeding (`statllm seed`) requires both an explicit `--db <path>` target and `--force` so production `statllm.db` cannot be overwritten by default.
  3. **Strict Bilingual UI Separation**: Academic methodology copy has a single source of truth in `web/static/methodology_i18n.js`. English mode (`?lang=en`) must render zero leaked Chinese characters, enforced by `scripts/audit_i18n.py`.
  4. **Anti-Poisoning Crowdsourcing & Authenticated Archive Import**: Crowdsourced `/api/evaluate` submissions are persisted only when the user opts in and explicitly supplies `claimed_model` (never auto-attributed to `top_model`), skipping duplicates and assigning weight `0.2`. Archive import (`/api/archive/import`) stays disabled unless `STATLLM_ADMIN_TOKEN` is configured and verified with constant-time comparison and a 50 MB size ceiling.
  5. **Strict CI vs. CD Separation & Release Authorization**: Daily `push` / `pull_request` CI runs fast deterministic checks only (`pytest`, lint, DB read-only integrity, doc guard, Compose config validation). Multi-arch Docker builds and pushes trigger strictly on `v*` tags or manual `workflow_dispatch` after passing pre-release verification and a live `/api/stats` container smoke check; `:latest` updates only for non-prerelease tags. `git push`, Git tags, and GitHub Releases require explicit owner authorization.
  6. **Zero Secret & Host-Path Leakage**: Tracked files never contain API keys (read strictly from `OPENROUTER_KEY` or gitignored `.env`) or workstation-specific absolute paths.
- **Rejected Alternatives**:
  - White-box weight/logprob dependencies or cloud-only evaluation backends.
  - Auto-attributing crowdsourced evaluation outputs to `top_model` (causes feedback-loop poisoning).
  - Building or pushing Docker container images on everyday `main` pushes.

## Part II — AI-Derived Implementation (`Authority: ai-derived`)

*Replaceable implementation layer serving Part I. Refactor or replace freely whenever a cleaner structure serves Part I better.*

### Repository Module Map

```text
StatLLM/
├── statllm/
│   ├── probes.py          # ArrayProbe base class, 12 ALL_PROBES, 5 core PROBES, trait & feature extractors
│   ├── database.py        # SQLite weighted sample store, token_counts & probe_matrices cache
│   ├── likelihood.py      # Element-level Dirichlet (beta=0.25) / big5 / S_5 / CVC likelihood & exact H0
│   ├── pooling.py         # LOO-CV scalar log-linear pooling (w_p in [0.15, 1.50]) & H_pop OOD diagnostics
│   ├── uncertainty.py     # Probe-stratified B=800 block Bootstrap, finite-ref variance floor & advisory
│   ├── engine.py          # LikelihoodEvaluator orchestration facade
│   ├── matrix.py          # Weight-aware LOO pairwise probability margin matrix & 2-class MDI
│   ├── stability_data.py  # Precomputed LOO-CV probe calibration weights & downside stability matrix
│   ├── cluster.py         # Hellinger unit-sphere neutral-subspace 2D PCA projector
│   ├── perturbations.py   # Multi-axis prompt perturbation engine & stratified T in [0.40, 1.10]
│   ├── archive.py         # Self-contained ZIP export/verification/import bundle with SHA-256 checks
│   ├── seed_data.py       # Synthetic test fixtures strictly for ephemeral dev/test databases
│   └── cli.py             # Programmatic CLI (probes / stats / eval / serve / seed / --version)
├── web/
│   ├── app.py             # FastAPI REST routes, Pydantic validation, lazy/lifespan warmup & auth
│   └── static/            # index.html, app.js, methodology_i18n.js, style.css
├── scripts/
│   ├── collect.py         # Parameterized real-API collector (--dry-run / --config / balance circuit-breaker)
│   ├── audit_i18n.py      # Playwright end-to-end bilingual purity audit (ephemeral temp DB)
│   ├── check_docs_architecture.py  # Mechanical CI guard for the four-layer documentation architecture
│   ├── build_stability_data.py     # LOO-CV 4-term composite calibration weight & stability generator
│   └── precompute_matrices.py      # Offline probe_matrices cache precomputation
└── tests/                 # test_engine, test_math_invariants, test_matrix, test_cluster, test_probes, test_web_app
```

### Inference Pipeline

```mermaid
flowchart TD
    Query["User Multi-Round Probe Responses"] --> Parse["ArrayProbe Parsing & Duplicate Detection (probes.py)"]
    Parse --> Score["Element-Level Exact Probabilities & Composite Pseudo-LL (likelihood.py)"]
    DB[("SQLite Fingerprint DB (statllm.db)")] --> Score

    Score --> Pool["LOO-CV Scalar Log-Linear Pooling w_p in 0.15..1.50 (pooling.py)"]
    Score --> Fit["Exact Combinatorial H0 Independent Fitness"]
    Score --> OOD["H_pop Pooled-LLM Specificity OOD Diagnostics (pooling.py)"]
    Score --> Boot["Stratified B=800 Block Bootstrap & Ref Variance Floor (uncertainty.py)"]
    Boot --> Adv["Sigmoid-Jacobian Sample-Size Advisory"]

    Parse --> PCA["Hellinger Neutral-Subspace 2D PCA (cluster.py)"]
    PCA --> Canvas["Screen-Space Unbiased Covariance Bootstrap Ellipses"]
```

### Operational & Runtime Semantics

- **Warmup & Concurrency**: `web.app.create_app()` defers `ClusterProjector.fit()` and matrix warmup to the FastAPI lifespan hook (or lazy first route access) guarded by a process-local `threading.RLock`.
- **Cache Coherence**: Mutations via `/api/evaluate` (with explicit consent + `claimed_model`), `/api/contribute`, or `/api/archive/import` clear `LikelihoodEvaluator`, `Database` stats, and `statllm.matrix` caches and refit `ClusterProjector`.
- **SQLite WAL Checkpointing**: After any authorized empirical write via `scripts/collect.py`, run `db.checkpoint_wal()` (`PRAGMA wal_checkpoint(TRUNCATE)`) and refit `ClusterProjector(db).fit()`.

### Extension Runbooks

#### Adding a New Model (Requires Real API Key)
1. Declare model metadata (`name`, `display_name`, `provider`, `color`, `channel`, `model_id`) in a standalone JSON config.
2. Preview the collection plan with `python3 scripts/collect.py --config <cfg.json> --probes all --target-per-probe 41 --dry-run --json`.
3. Execute collection against the authorized target database (uses `statllm/perturbations.py` multi-axis perturbations and stratified temperatures $T \in [0.40, 1.10]$, followed by WAL checkpoint and PCA refit).
4. Refresh precomputed artifacts (`scripts/precompute_matrices.py`, `scripts/build_stability_data.py`), then verify with `pytest -v tests/` and `python3 scripts/audit_i18n.py`.

#### Adding a New Discrete Probe
1. Subclass `ArrayProbe` in `statllm/probes.py`, implement `_parse_elements` / `parse`, and register in `compute_probe_traits`, `extract_token_features`, `ALL_PROBES` (and `PROBES` if Tier A/B).
2. Update `EXACT_PROBE_VOCAB_SIZES` and exact combinatorial $H_0$ rules in `statllm/likelihood.py`, then add parsing and combinatorial identity tests in `tests/test_probes.py` and `tests/test_math_invariants.py`.
3. Add localized bilingual titles and prompts to `PROBE_I18N` in `web/static/app.js` and pass `scripts/audit_i18n.py`.
