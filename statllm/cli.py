"""
StatLLM Command Line Interface.
"""

import argparse
import sys
import json
from typing import Optional, List
import uvicorn
from statllm.database import Database
from statllm.engine import LikelihoodEvaluator
from statllm.seed_data import seed_database
from statllm.probes import list_probes


def main(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(
        prog="statllm",
        description="StatLLM: Statistical LLM Fingerprinting & Model Attribution Framework"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: seed
    seed_p = subparsers.add_parser(
        "seed",
        help="Initialize and seed a test/dev database with synthetic fixture distributions (requires --force)"
    )
    seed_p.add_argument("--db", default="statllm.db", help="Database file path (default: statllm.db)")
    seed_p.add_argument("--samples", type=int, default=150, help="Samples per probe per model (default: 150)")
    seed_p.add_argument(
        "--force",
        action="store_true",
        help="Confirm wiping the target database and writing synthetic fixture data (see AGENTS.md Invariant #1)"
    )

    # Command: stats
    stats_p = subparsers.add_parser("stats", help="Show database overview and sample counts")
    stats_p.add_argument("--db", default="statllm.db", help="Database file path")

    # Command: probes
    subparsers.add_parser("probes", help="List all standardized probe questions")

    # Command: serve
    serve_p = subparsers.add_parser("serve", help="Start the StatLLM Web UI server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Host address (default: 0.0.0.0)")
    serve_p.add_argument("--port", type=int, default=8008, help="Port (default: 8008)")
    serve_p.add_argument("--db", default="statllm.db", help="Database file path")

    # Command: eval
    eval_p = subparsers.add_parser("eval", help="Evaluate a sample from CLI")
    eval_p.add_argument("--db", default="statllm.db", help="Database file path")
    eval_p.add_argument("--probe", required=True, help="Probe ID (e.g. arr_int5, arr_color5)")
    eval_p.add_argument("text", help="Raw model response text")

    args = parser.parse_args(argv)

    if args.command == "seed":
        if not args.force:
            print(
                "[BLOCKED] Refusing to overwrite database with synthetic seed data without --force.\n"
                "Per AGENTS.md Invariant #1 (Zero-Synthetic Empirical Invariant), production baseline "
                "databases (e.g., statllm.db) must contain 100% real LLM API observations.\n"
                "Re-run with --force ONLY when initializing a temporary test/development database.",
                file=sys.stderr
            )
            sys.exit(1)
        print(
            f"[WARNING] Overwriting '{args.db}' with synthetic test fixture data (--force supplied).",
            file=sys.stderr
        )
        db = Database(args.db)
        seed_database(db, samples_per_probe=args.samples)
        db.checkpoint_wal()
        print("Synthetic fixture database successfully seeded.")

    elif args.command == "stats":
        db = Database(args.db)
        stats = db.get_stats()
        print(json.dumps(stats, indent=2, ensure_ascii=False))

    elif args.command == "probes":
        for p in list_probes():
            print(f"[{p['id']}] {p['title']}")
            print(f"  Prompt: {p['prompt']}")
            print(
                f"  Category: {p['category']} | Length: {p['expected_length']} | "
                f"Vocab size: {p['element_vocab_size']}\n"
            )

    elif args.command == "serve":
        from web.app import create_app
        app = create_app(db_path=args.db)
        print(f"Starting StatLLM server at http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)

    elif args.command == "eval":
        db = Database(args.db)
        evaluator = LikelihoodEvaluator(db)
        res = evaluator.evaluate([{"probe_id": args.probe, "raw_text": args.text}])
        print("\n--- StatLLM Evaluation Result ---")

        if res.get("has_invalid_submissions"):
            print("[WARNING] Invalid submission detected — attribution metrics may be unreliable!")
            for w in res.get("validation_warnings", []):
                print(f"  - {w.get('message', 'Unparseable input')}")

        top_model = res["top_model"]
        ind_fit = res.get("independent_fitness", {})
        top_fit = res.get("top_fitness", ind_fit.get(top_model, 0.0))
        fit_ci = res.get("confidence_intervals_95", res.get("confidence_intervals", {})).get(top_model)

        posteriors = res.get("posteriors", {})
        top_post_model = max(posteriors.items(), key=lambda x: x[1])[0] if posteriors else top_model
        top_post = posteriors.get(top_post_model, 0.0)
        post_ci = res.get("confidence_intervals_posteriors", {}).get(top_post_model)

        print(f"Top Model (Open-World Fitness vs H0): {top_model} (Fitness = {top_fit * 100:.1f}%, 95% Fitness CI = {fit_ci})")
        print(f"Top Model (Closed-World Posterior):   {top_post_model} (P = {top_post * 100:.1f}%, 95% Posterior CI = {post_ci})")

        ood = res.get("ood_assessment")
        if isinstance(ood, dict) and ood.get("is_ood_suspect"):
            print(f"[OOD WARNING] {ood.get('ood_reason_en', 'Target may be out-of-distribution.')}")

        print(f"Independent Fitness: {json.dumps(ind_fit, indent=2, ensure_ascii=False)}")
        print(f"Posteriors: {json.dumps(posteriors, indent=2, ensure_ascii=False)}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
