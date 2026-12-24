# StatLLM — Instructions for AI Coding Agents

StatLLM is a black-box statistical LLM fingerprinting and model attribution framework operating purely on public discrete array probes (zero weights or logprobs required). `CLAUDE.md` is a relative symlink to this file; human documentation lives in [README.md](README.md) and [README_CN.md](README_CN.md).

## Navigation & Pre-Decision Gate (Read First)

- **Decision & Doc Ledger**: [docs/README.md](docs/README.md) — **read before any design choice, math/contract edit, config change, or release/ops task** (lists all `user-approved` anchors and every active design doc with concrete read triggers).
- **Parent / Umbrella Workspace Check**: Directory-based rule loaders stop at `.git`. Before cross-repo integration, scheduling, deployment, or release tasks, locate and read any parent/umbrella `AGENTS.md` via `git rev-parse --show-superproject-working-tree` (or inspect ancestor directories for an umbrella `AGENTS.md`).

## Non-Negotiable Local Invariants

1. **Zero-Synthetic Empirical & `statllm.db` Immutability**: `statllm.db` holds 100% authentic API samples; routine refactors, unit tests, CLI checks, and i18n audits must NEVER mutate `statllm.db` (always use isolated temp DBs and confirm `sha256sum statllm.db` invariance). See [methodology-and-data.md](docs/designs/methodology-and-data.md).
2. **Mathematical Single Source of Truth**: Probability constants and exact $H_0$ combinatorics live solely in `statllm/likelihood.py`; calibration bounds and $H_{\text{pop}}$ OOD live in `statllm/pooling.py`; $B=800$ block Bootstrap and finite-reference variance floor live in `statllm/uncertainty.py`. Sync any math change with `web/static/methodology_i18n.js`, `README.md`, `README_CN.md`, and `tests/test_math_invariants.py`.
3. **Strict Bilingual Separation**: Methodology copy lives solely in `web/static/methodology_i18n.js`; `?lang=en` must have zero Chinese character leaks (`scripts/audit_i18n.py` exit code `0`). See [architecture.md](docs/designs/architecture.md).
4. **Zero Secret & Host-Path Leakage**: Never commit API keys (use `OPENROUTER_KEY` or gitignored `.env`) or workstation absolute paths in tracked files.
5. **WAL Checkpoint After Authorized Sampling**: Only after authorized real-API writes via `scripts/collect.py`, run `db.checkpoint_wal()` and refit `ClusterProjector(db).fit()`.
6. **Explicit Authorization for Push, Tags & Releases**: Never run `git push`, create Git tags, or publish Releases without explicit owner instruction.
7. **Documentation Hygiene**: Every tracked `docs/designs/*.md` must declare `Status:` and `Authority:` within its first 10 lines and be indexed in [docs/README.md](docs/README.md). Keep this file concise (`<= 6144 B`); define rules once in Layer 3 docs and link here.

## Local Verification & Guard Commands

```bash
# 1. Documentation architecture guard
python3 scripts/check_docs_architecture.py

# 2. Full unit, math invariant, and version-parity tests (isolated temp DBs)
./.venv/bin/pytest -v tests/

# 3. Playwright bilingual purity audit (ephemeral temp DB, never touches statllm.db)
./.venv/bin/python scripts/audit_i18n.py

# 4. Read-only empirical DB integrity & SHA-256 check
sha256sum statllm.db

# 5. Unified collector dry-run plan (read-only, zero network)
./.venv/bin/python scripts/collect.py --models Grok-4.7 --probes core --rounds 2 --dry-run --json
```
