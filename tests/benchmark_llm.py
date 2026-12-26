"""Benchmark a local Ollama model vs. rules across all Track 2 scenarios.

Usage (from D:\\curio\\Curio_Recruitment_Kit):
    python tests/benchmark_llm.py
    python tests/benchmark_llm.py --model gemma3:1b --timeout 60
    python tests/benchmark_llm.py --model qwen2.5:3b --out runs/benchmark_qwen2.5_3b.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "round1" / "track2_decision"
STARTER_DIR = DATA_DIR / "starter"
sys.path.insert(0, str(STARTER_DIR))

from decision import check_format, check_rules, decide  # noqa: E402
from llm import DEFAULT_MODEL, make_llm_fn, ollama_chat  # noqa: E402


def _short_action(action: dict) -> str:
    name = action.get("action", "?")
    if name == "MOVE_TO_ADJACENT_LOCATION":
        return f"MOVE({action.get('direction', '?')})"
    if name in ("INSPECT", "TAKE_PICTURE"):
        return f"{name}({action.get('target', '?')})"
    if name == "STOP_AND_REPORT":
        found = action.get("report", {}).get("found")
        return f"STOP(found={found})"
    return str(name)


def run_benchmark(
    model: str = DEFAULT_MODEL,
    timeout: float = 60.0,
    host: str | None = None,
    use_schema: bool = True,
) -> dict:
    scenarios = json.loads((DATA_DIR / "scenarios.json").read_text())
    priors_by_id = {
        e["id"]: e for e in json.loads((DATA_DIR / "prior_experiences.json").read_text())
    }

    rows: list[dict] = []
    chat_kwargs: dict = {"timeout": timeout}
    if host is not None:
        chat_kwargs["host"] = host

    header = (
        f"{'Scenario':<30} {'Rules':<18} {'LLM':<18} {'Source':<9} "
        f"{'Try':>3} {'Time':>6} {'Match':<6}"
    )
    print(f"Benchmarking model={model!r} (schema={use_schema}, timeout={timeout}s)")
    print(header)
    print("-" * len(header))

    for sc in scenarios:
        priors = [priors_by_id[i] for i in sc["prior_experience_ids"]]
        rules_out = decide(
            sc["instruction"],
            sc["current_observation"],
            priors,
            sc["current_run_memory"],
        )

        llm_fn = make_llm_fn(
            ollama_chat,
            model=model,
            use_schema=use_schema,
            **chat_kwargs,
        )
        t0 = time.perf_counter()
        llm_out = decide(
            sc["instruction"],
            sc["current_observation"],
            priors,
            sc["current_run_memory"],
            llm_fn=llm_fn,
            mode="llm",
        )
        elapsed_s = round(time.perf_counter() - t0, 2)

        fmt_problems = check_format(llm_out["action"], sc["current_observation"])
        rule_problems = check_rules(
            llm_out["action"],
            sc["current_observation"],
            sc["instruction"],
            sc["current_run_memory"],
        )
        exact_match = llm_out["action"] == rules_out["action"]
        action_name_match = (
            llm_out["action"].get("action") == rules_out["action"].get("action")
        )
        attempts = len(llm_fn.history)
        match_label = "EXACT" if exact_match else ("TYPE" if action_name_match else "DIFF")

        print(
            f"{sc['id']:<30} {_short_action(rules_out['action']):<18} "
            f"{_short_action(llm_out['action']):<18} {llm_out['source']:<9} "
            f"{attempts:>3} {elapsed_s:>5.1f}s {match_label:<6}"
        )
        gate_errors = [h["errors_in"] for h in llm_fn.history if h.get("errors_in")]
        for errs in gate_errors:
            print(f"    -> retry reason: {'; '.join(errs)}")

        rows.append(
            {
                "scenario_id": sc["id"],
                "rules_action": rules_out["action"],
                "rules_reason": rules_out["reason"],
                "llm_source": llm_out["source"],
                "llm_action": llm_out["action"],
                "llm_reason": llm_out["reason"],
                "llm_confidence": llm_out["confidence"],
                "llm_unknowns": llm_out["unknowns"],
                "attempts": attempts,
                "elapsed_s": elapsed_s,
                "exact_match": exact_match,
                "action_name_match": action_name_match,
                "format_problems": fmt_problems,
                "rule_problems": rule_problems,
                "retry_errors_in": [h["errors_in"] for h in llm_fn.history],
                "attempt_errors": [h["validation_errors"] for h in llm_fn.history],
            }
        )

    total = len(rows)
    first_try = sum(1 for r in rows if r["llm_source"] == "llm" and r["attempts"] == 1)
    retry_fixed = sum(1 for r in rows if r["llm_source"] == "llm" and r["attempts"] == 2)
    fallbacks = sum(1 for r in rows if r["llm_source"] == "fallback")
    exact_matches = sum(1 for r in rows if r["exact_match"])
    type_matches = sum(1 for r in rows if r["action_name_match"])
    total_time = round(sum(r["elapsed_s"] for r in rows), 2)
    avg_time = round(total_time / total, 2) if total else 0.0
    final_violations = sum(
        1 for r in rows if r["format_problems"] or r["rule_problems"]
    )

    summary = {
        "model": model,
        "use_schema": use_schema,
        "timeout_s": timeout,
        "total_scenarios": total,
        "first_try_llm": first_try,
        "retry_fixed_llm": retry_fixed,
        "fallbacks": fallbacks,
        "exact_match_vs_rules": exact_matches,
        "action_type_match_vs_rules": type_matches,
        "final_format_or_rule_violations": final_violations,
        "total_time_s": total_time,
        "avg_time_s": avg_time,
    }

    print("-" * len(header))
    print(
        f"Summary: first_try={first_try}/{total}, retry_fixed={retry_fixed}/{total}, "
        f"fallback={fallbacks}/{total}, exact_match={exact_matches}/{total}, "
        f"type_match={type_matches}/{total}, violations={final_violations}/{total}, "
        f"total={total_time:.1f}s, avg={avg_time:.1f}s/scenario"
    )
    return {"summary": summary, "results": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Ollama vs rules on Track 2 scenarios.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-call timeout in seconds (default: 60)")
    parser.add_argument("--host", default=None, help="Optional Ollama host URL")
    parser.add_argument("--no-schema", action="store_true", help="Disable JSON schema format constraint (ablation)")
    parser.add_argument("--out", default=None, help="Optional JSON output file path")
    args = parser.parse_args()

    report = run_benchmark(
        model=args.model,
        timeout=args.timeout,
        host=args.host,
        use_schema=not args.no_schema,
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        print(f"Saved JSON report to {out_path}")


if __name__ == "__main__":
    main()
