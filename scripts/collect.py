#!/usr/bin/env python3
"""
StatLLM Unified Empirical Benchmark Collector CLI.

Replaces the legacy one-off collection scripts with a single parameterized,
idempotent, budget-guarded CLI supporting:
- Target-per-probe top-up (`--target-per-probe N`)
- Target-per-model balanced top-up (`--target-per-model N`)
- Fixed-round sampling (`--rounds N`)
- Declarative JSON model catalogs (`--config models.json`) or built-in 13-model catalog
- Multi-axis prompt perturbations and stratified temperature/top-p sampling
- OpenRouter balance guard, SQLite WAL checkpoint, and 2D PCA re-fit
- Zero-network `--dry-run` planning (read-only on existing databases)

Complies with all AGENTS.md invariants:
- Zero-Synthetic Empirical Invariant (100% real API calls)
- Zero Secret Leakage Invariant (keys via environment / gitignored .env only)
- SQLite WAL Checkpoint Invariant (`db.checkpoint_wal()`)
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from statllm.cluster import ClusterProjector
from statllm.database import Database
from statllm.perturbations import (
    PERTURBATION_TYPES,
    apply_perturbation,
    estimate_tokens,
    get_diverse_top_p,
    get_stratified_temperature,
)
from statllm.probes import ALL_PROBES, PROBES

DEFAULT_OPENROUTER_BASE = "https://openrouter.ai/api/v1"

# Canonical catalog of the 13 active flagship models (override/extend via --config JSON)
DEFAULT_MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    "Claude-Sonnet-5.5": {
        "display_name": "Claude Sonnet 5.5",
        "provider": "Anthropic",
        "color": "#d97706",
        "channel": "openrouter",
        "model_id": "anthropic/claude-sonnet-5.5",
        "max_tokens": 250,
    },
    "DeepSeek-V4.1-Flash": {
        "display_name": "DeepSeek V4.1 Flash",
        "provider": "DeepSeek",
        "color": "#06b6d4",
        "channel": "openrouter",
        "model_id": "deepseek/deepseek-v4.1-flash",
        "max_tokens": 300,
    },
    "GLM-5.3": {
        "display_name": "Zhipu GLM-5.3",
        "provider": "Zhipu AI",
        "color": "#7c3aed",
        "channel": "openrouter",
        "model_id": "z-ai/glm-5.3-flash",
        "max_tokens": 250,
    },
    "GPT-5.6-Luna": {
        "display_name": "GPT-5.6 Luna",
        "provider": "OpenAI",
        "color": "#10b981",
        "channel": "openrouter",
        "model_id": "openai/gpt-5.6-luna",
        "max_tokens": 250,
    },
    "GPT-6-Astra": {
        "display_name": "GPT-6 Astra",
        "provider": "OpenAI",
        "color": "#059669",
        "channel": "openrouter",
        "model_id": "openai/gpt-6-astra",
        "max_tokens": 250,
    },
    "GPT-6-Luna": {
        "display_name": "GPT-6 Luna",
        "provider": "OpenAI",
        "color": "#047857",
        "channel": "openrouter",
        "model_id": "openai/gpt-6-luna",
        "max_tokens": 250,
    },
    "Gemini-2.5-Flash": {
        "display_name": "Gemini 2.5 Flash",
        "provider": "Google",
        "color": "#2563eb",
        "channel": "openrouter",
        "model_id": "google/gemini-2.5-flash",
        "max_tokens": 250,
    },
    "Gemini-Pro-Latest": {
        "display_name": "Gemini Pro (Latest)",
        "provider": "Google",
        "color": "#3b82f6",
        "channel": "openrouter",
        "model_id": "~google/gemini-pro-latest",
        "max_tokens": 450,
    },
    "Gemma-4-31B": {
        "display_name": "Gemma 4 31B",
        "provider": "Google",
        "color": "#60a5fa",
        "channel": "openrouter",
        "model_id": "google/gemma-4-31b-it",
        "max_tokens": 250,
    },
    "Grok-4.7": {
        "display_name": "Grok 4.7",
        "provider": "xAI",
        "color": "#0284c7",
        "channel": "openrouter",
        "model_id": "x-ai/grok-4.7",
        "max_tokens": 250,
    },
    "Llama-3.3-70B": {
        "display_name": "Llama 3.3 70B",
        "provider": "Meta",
        "color": "#4f46e5",
        "channel": "openrouter",
        "model_id": "meta-llama/llama-3.3-70b-instruct",
        "max_tokens": 250,
    },
    "MiniMax-M3": {
        "display_name": "MiniMax M3",
        "provider": "MiniMax",
        "color": "#ec4899",
        "channel": "openrouter",
        "model_id": "minimax/minimax-m3",
        "max_tokens": 300,
    },
    "Qwen-3.8-Max": {
        "display_name": "Qwen 3.8 Max",
        "provider": "Alibaba Cloud",
        "color": "#ea580c",
        "channel": "openrouter",
        "model_id": "qwen/qwen3.8-max-prime",
        "max_tokens": 250,
    },
}


def load_dotenv(env_path: Path = Path(".env")) -> None:
    """Loads key=value pairs from a local .env file without overriding existing env vars."""
    if not env_path.is_file():
        return
    with env_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                key, val = stripped.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip("\"'"))


def load_model_catalog(config_path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """Loads model definitions from JSON config or returns the canonical catalog."""
    if not config_path:
        return dict(DEFAULT_MODEL_CATALOG)
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {entry["name"]: entry for entry in raw}
    if isinstance(raw, dict):
        return raw
    raise ValueError("Model config JSON must be a dict keyed by model name or a list of model objects.")


def resolve_probe_ids(probe_arg: str) -> List[str]:
    if probe_arg == "core":
        return list(PROBES.keys())
    if probe_arg == "all":
        return list(ALL_PROBES.keys())
    pids = [p.strip() for p in probe_arg.split(",") if p.strip()]
    unknown = [p for p in pids if p not in ALL_PROBES]
    if unknown:
        raise ValueError(f"Unknown probe ID(s): {', '.join(unknown)}. Valid: {', '.join(ALL_PROBES.keys())}")
    return pids


def resolve_models(model_arg: str, catalog: Dict[str, Dict[str, Any]]) -> List[str]:
    if model_arg == "all":
        return sorted(catalog.keys())
    names = [m.strip() for m in model_arg.split(",") if m.strip()]
    unknown = [m for m in names if m not in catalog]
    if unknown:
        raise ValueError(f"Unknown model(s): {', '.join(unknown)}. Available: {', '.join(sorted(catalog.keys()))}")
    return names


def read_existing_counts_readonly(db_path: str, models: List[str], probe_ids: List[str]) -> Dict[str, Dict[str, int]]:
    """Reads existing valid sample counts per (model, probe) strictly read-only."""
    counts: Dict[str, Dict[str, int]] = {m: {p: 0 for p in probe_ids} for m in models}
    path_obj = Path(db_path)
    if not path_obj.exists():
        return counts
    uri = f"file:{path_obj.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT model_name, probe_id, COUNT(*) FROM samples WHERE is_valid = 1 GROUP BY model_name, probe_id"
        )
        for m, pid, cnt in cur.fetchall():
            if m in counts and pid in counts[m]:
                counts[m][pid] = int(cnt)
    except sqlite3.OperationalError:
        pass
    finally:
        conn.close()
    return counts


def plan_tasks(
    existing_counts: Dict[str, Dict[str, int]],
    models: List[str],
    probe_ids: List[str],
    *,
    rounds: Optional[int] = None,
    target_per_probe: Optional[int] = None,
    target_per_model: Optional[int] = None,
) -> List[Tuple[str, str]]:
    """Deterministically builds the list of (model_name, probe_id) sampling tasks."""
    tasks: List[Tuple[str, str]] = []
    if target_per_probe is not None:
        for m in models:
            for pid in probe_ids:
                needed = max(0, target_per_probe - existing_counts[m][pid])
                tasks.extend((m, pid) for _ in range(needed))
    elif target_per_model is not None:
        for m in models:
            cur = dict(existing_counts[m])
            needed = max(0, target_per_model - sum(cur.values()))
            for _ in range(needed):
                p_min = min(probe_ids, key=lambda p: (cur[p], p))
                tasks.append((m, p_min))
                cur[p_min] += 1
    else:
        n_rounds = max(1, rounds or 1)
        for m in models:
            for pid in probe_ids:
                tasks.extend((m, pid) for _ in range(n_rounds))
    return tasks


def check_openrouter_balance(api_base: str, api_key: str) -> Optional[float]:
    if not api_key or "openrouter.ai" not in api_base:
        return None
    try:
        req = urllib.request.Request(
            f"{api_base.rstrip('/')}/auth/key",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            rem = data.get("data", {}).get("limit_remaining")
            return float(rem) if rem is not None else None
    except Exception:
        return None


def query_openai_compatible(
    api_base: str,
    api_key: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout: int = 35,
) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-Title": "StatLLM",
    }
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    url = f"{api_base.rstrip('/')}/chat/completions"

    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=headers, data=json.dumps(payload).encode("utf-8"))
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                choice = data.get("choices", [{}])[0]
                msg = choice.get("message", {})
                content = msg.get("content") or choice.get("text") or ""
                reasoning = msg.get("reasoning") or ""
                usage = data.get("usage", {})
                p_tok = int(usage.get("prompt_tokens") or estimate_tokens(prompt))
                c_tok = int(usage.get("completion_tokens") or estimate_tokens(content))
                t_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
                return {
                    "content": content.strip(),
                    "reasoning": reasoning.strip(),
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": t_tok,
                }
        except urllib.error.HTTPError as e:
            time.sleep((2.0 if e.code == 429 else 1.0) * (attempt + 1))
        except Exception:
            time.sleep(1.5 * (attempt + 1))

    return {"content": "", "reasoning": "", "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def query_opencode(model_id: str, prompt: str, timeout: int = 35) -> Dict[str, Any]:
    cmd = ["opencode", "run", prompt, "-m", model_id]
    for _ in range(2):
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            out = re.sub(r"^>.*?\n+", "", res.stdout).strip()
            if out:
                p_tok = estimate_tokens(prompt)
                c_tok = estimate_tokens(out)
                return {
                    "content": out,
                    "reasoning": "",
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": p_tok + c_tok,
                }
        except Exception:
            time.sleep(1.0)
    return {"content": "", "reasoning": "", "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified empirical benchmark collector for StatLLM (real API calls only)."
    )
    parser.add_argument("--db", default="statllm.db", help="Target SQLite database path (default: statllm.db)")
    parser.add_argument("--config", default=None, help="Optional JSON file defining model catalog")
    parser.add_argument("--models", default="all", help="Comma-separated model names or 'all'")
    parser.add_argument("--probes", default="core", help="'core' (5), 'all' (12), or comma-separated probe IDs")

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rounds", type=int, default=None, help="Collect N fresh rounds per (model, probe)")
    mode.add_argument("--target-per-probe", type=int, default=None, help="Top up each (model, probe) to N samples")
    mode.add_argument("--target-per-model", type=int, default=None, help="Balance each model to N total samples")

    parser.add_argument(
        "--perturbation",
        default="auto",
        choices=["auto", *PERTURBATION_TYPES],
        help="Perturbation mode (default: auto = balanced 25%% each)",
    )
    parser.add_argument("--api-base", default=DEFAULT_OPENROUTER_BASE, help="OpenAI-compatible API base URL")
    parser.add_argument("--api-key-env", default="OPENROUTER_KEY", help="Env var holding API key (default: OPENROUTER_KEY)")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent worker threads (default: 8)")
    parser.add_argument("--min-balance", type=float, default=0.20, help="OpenRouter safety stop threshold in USD")
    parser.add_argument("--no-pca-refit", action="store_true", help="Skip 2D PCA re-fit after collection")
    parser.add_argument("--dry-run", action="store_true", help="Plan tasks read-only without calling APIs or writing DB")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary (dry-run / completion)")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)

    try:
        catalog = load_model_catalog(args.config)
        models = resolve_models(args.models, catalog)
        probe_ids = resolve_probe_ids(args.probes)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    existing = read_existing_counts_readonly(args.db, models, probe_ids)
    tasks = plan_tasks(
        existing,
        models,
        probe_ids,
        rounds=args.rounds,
        target_per_probe=args.target_per_probe,
        target_per_model=args.target_per_model,
    )

    if args.dry_run:
        summary = {
            "dry_run": True,
            "db_path": args.db,
            "models": models,
            "probes": probe_ids,
            "planned_tasks": len(tasks),
            "perturbation": args.perturbation,
            "by_model": {m: sum(1 for tm, _ in tasks if tm == m) for m in models},
        }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"[DRY-RUN] DB={args.db} | Models={len(models)} | Probes={len(probe_ids)} | Tasks={len(tasks)}")
            for m, cnt in summary["by_model"].items():
                print(f"  - {m:22s}: +{cnt} planned calls")
        return 0

    api_key = os.environ.get(args.api_key_env, "").strip()
    needs_http = any(catalog[m].get("channel", "openrouter") != "opencode" for m, _ in tasks)
    if needs_http and not api_key:
        print(
            f"Error: Environment variable {args.api_key_env} is not set. "
            "Configure it in your shell or gitignored .env file before running live collection.",
            file=sys.stderr,
        )
        return 1

    if not tasks:
        if args.json:
            print(json.dumps({"planned_tasks": 0, "collected": 0, "status": "up_to_date"}))
        else:
            print("All target quotas already met (0 tasks to run).")
        return 0

    db = Database(args.db)
    for m in models:
        cfg = catalog[m]
        db.add_model(
            name=m,
            display_name=cfg.get("display_name", m),
            provider=cfg.get("provider", ""),
            color=cfg.get("color", "#3b82f6"),
        )

    db_lock = threading.Lock()
    stop_event = threading.Event()
    call_counter = 0
    pert_arg = None if args.perturbation == "auto" else args.perturbation

    def run_unit(model_name: str, probe_id: str) -> bool:
        nonlocal call_counter
        if stop_event.is_set():
            return False
        cfg = catalog[model_name]
        probe = ALL_PROBES[probe_id]
        channel = cfg.get("channel", "openrouter")

        with db_lock:
            call_counter += 1
            cur_calls = call_counter

        if cur_calls % 80 == 0 and channel == "openrouter":
            rem = check_openrouter_balance(args.api_base, api_key)
            if rem is not None and rem < args.min_balance:
                print(
                    f"[SAFETY STOP] Balance ${rem:.3f} < ${args.min_balance:.2f}; halting remaining calls.",
                    file=sys.stderr,
                )
                stop_event.set()
                return False

        for _attempt in range(3):
            if stop_event.is_set():
                return False
            full_prompt, actual_pert, pert_prefix = apply_perturbation(
                probe, perturbation_type=pert_arg, diverse_phrasing=True
            )
            temp = get_stratified_temperature()
            top_p = get_diverse_top_p()
            if channel == "opencode":
                res = query_opencode(cfg["model_id"], full_prompt)
            else:
                res = query_openai_compatible(
                    args.api_base,
                    api_key,
                    cfg["model_id"],
                    full_prompt,
                    max_tokens=int(cfg.get("max_tokens", 250)),
                    temperature=temp,
                    top_p=top_p,
                )

            raw_text = res["content"]
            if not raw_text and res["reasoning"]:
                if probe.parse(res["reasoning"])["is_valid"]:
                    raw_text = res["reasoning"]
            if not raw_text:
                continue

            parsed = probe.parse(raw_text)
            if not parsed["is_valid"]:
                continue

            with db_lock:
                db.add_sample(
                    model_name=model_name,
                    probe_id=probe_id,
                    raw_text=raw_text,
                    parsed_tokens=parsed["parsed_tokens"],
                    traits=parsed.get("traits", {}),
                    is_valid=True,
                    strictly_complied=parsed["strictly_complied"],
                    source_type="official",
                    weight=1.0,
                    prompt_tokens=res["prompt_tokens"],
                    completion_tokens=res["completion_tokens"],
                    total_tokens=res["total_tokens"],
                    perturbation_type=actual_pert,
                    perturbation_prefix=pert_prefix,
                    temperature=temp,
                )
            return True
        return False

    random.shuffle(tasks)
    collected = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(run_unit, m, pid) for m, pid in tasks]
        for fut in as_completed(futures):
            if fut.result():
                collected += 1

    db.checkpoint_wal()
    if not args.no_pca_refit:
        ClusterProjector(db).fit()

    report = {"planned_tasks": len(tasks), "collected": collected, "stopped_by_balance": stop_event.is_set()}
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Completed: {collected}/{len(tasks)} valid empirical samples recorded and WAL-checkpointed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
