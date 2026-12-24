# Documentation & Decision Ledger

Single entry point for all binding user decisions and active design/operations documents in **StatLLM**. Read this ledger before proposing architecture changes, modifying statistical contracts, touching `statllm.db`, or altering CI/CD workflows.

## User-Approved Anchors (`Authority: user-approved`)

Binding decisions approved by the owner. Never override silently; surface tradeoffs and obtain explicit approval before changing any row.

| Domain | Binding Decision / Anchor | Scope | Canonical Doc |
| --- | --- | --- | --- |
| Empirical Data | `statllm.db` holds 100% real API observations (zero synthetic rows); tests, CLI smoke checks, and audits must use isolated temp DBs and keep `statllm.db` byte-identical. | `statllm.db`, `tests/`, `scripts/` | [methodology-and-data.md](designs/methodology-and-data.md#part-i--user-design--binding-anchors-authority-user-approved) |
| Math SSoT | Probability constants ($\beta=0.25, \lambda=0.50, \beta_{\text{ex}}=0.02$), exact $H_0$ combinatorics, pooling bounds ($[0.15, 1.50]$), and $B=800$ block Bootstrap live solely in `likelihood.py`, `pooling.py`, `uncertainty.py` and sync with `methodology_i18n.js`, READMEs, and tests. | `statllm/`, `web/static/`, `tests/` | [methodology-and-data.md](designs/methodology-and-data.md#part-i--user-design--binding-anchors-authority-user-approved) |
| Open-World & PCA | Always pair exact-$H_0$ Fitness with $H_{\text{pop}}$ specificity; 2D PCA projects strictly on observed neutral subspaces with zero circular posterior shrinkage. | `statllm/pooling.py`, `statllm/cluster.py` | [methodology-and-data.md](designs/methodology-and-data.md#part-i--user-design--binding-anchors-authority-user-approved) |
| Bilingual UI | Methodology copy lives solely in `web/static/methodology_i18n.js`; `?lang=en` renders zero Chinese characters (verified by `scripts/audit_i18n.py`). | `web/static/`, `scripts/audit_i18n.py` | [architecture.md](designs/architecture.md#part-i--user-design--binding-anchors-authority-user-approved) |
| CLI & Security | `statllm` CLI and HTTP API return structured JSON over shared core contracts; `seed --db` is mandatory + `--force`; archive import requires `STATLLM_ADMIN_TOKEN`; zero secrets or host paths in git. | `statllm/cli.py`, `web/app.py`, repo | [architecture.md](designs/architecture.md#part-i--user-design--binding-anchors-authority-user-approved) |
| CI vs. CD & Release | Push/PR CI runs fast deterministic checks only; Docker multi-arch build/push runs strictly on `v*` tags or `workflow_dispatch` after pre-release verification and `/api/stats` smoke test (`:latest` excludes prereleases). No unapproved `git push`, tags, or releases. | `.github/workflows/` | [architecture.md](designs/architecture.md#part-i--user-design--binding-anchors-authority-user-approved) |

## Active Docs Routing Table

Every tracked design doc and operational guide in this repository appears here with its concrete read trigger.

| Document | Status | Authority | When to Read (Trigger) |
| --- | --- | --- | --- |
| [designs/architecture.md](designs/architecture.md) | `active` | `mixed (Part I user-approved; Part II ai-derived)` | Before changing module boundaries, HTTP/CLI interfaces, caching/warmup behavior, CI/CD pipelines, or adding a new model/probe. |
| [designs/methodology-and-data.md](designs/methodology-and-data.md) | `active` | `mixed (Part I user-approved; Part II ai-derived)` | Before editing likelihood formulas, $H_0$ combinatorics, pooling weights, Bootstrap CIs, PCA projection, or sampling `statllm.db`. |
| [../deploy/README.md](../deploy/README.md) | `active` | `ai-derived` | Before deploying, upgrading, configuring Nginx reverse proxy, or troubleshooting the standalone Docker container setup. |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | `active` | `user-approved` | Before preparing external PRs or onboarding contributors to probe/test conventions. |
| [../SECURITY.md](../SECURITY.md) | `active` | `user-approved` | Before handling vulnerability reports, token configuration, or security disclosures. |
