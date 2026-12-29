"""Combined evaluation and ablation harness for Curio Round 1 Track 2.

Compares across built-in (`scenarios.json`), custom (`tests/custom_scenarios.json`), or both:
  1. rules                : Deterministic rules baseline (`decide(..., mode="rules")`)
  2. llm_raw              : Single-shot Ollama (schema on), NO gate retry, NO fallback
  3. llm_gated_fallback   : Full system (schema on + check_format/check_rules + 1 retry + fallback)
  4. ablation_no_schema   : Full system WITHOUT JSON schema constraint (`use_schema=False`)
  5. ablation_no_priors   : Full system WITH `prior_experiences=[]`
  6. ablation_no_memory   : Full system WITH `current_run_memory=[]` (scored against TRUE memory)

Usage (from D:\\curio\\Curio_Recruitment_Kit):
    python tests/evaluate.py --mock --suite all
    python tests/evaluate.py --model qwen2.5:3b --suite built_in --out runs/eval_builtin.json
    python tests/evaluate.py --model qwen2.5:3b --suite all --out runs/eval_all.json --md-out runs/eval_all.md
    python tests/evaluate.py --configs rules,llm_raw,llm_gated_fallback --suite custom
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
CUSTOM_SCENARIOS_PATH = Path(__file__).resolve().parent / "custom_scenarios.json"
sys.path.insert(0, str(STARTER_DIR))

from decision import (  # noqa: E402
    check_format,
    check_rules,
    decide,
    extract_context,
    normalize_memory,
    normalize_observation,
    parse_json,
    parse_mission,
)
from llm import DEFAULT_MODEL, MockLLM, build_decision_prompt, make_llm_fn, ollama_chat  # noqa: E402
from schemas import LLMProposal, validate_llm_proposal  # noqa: E402

ALL_CONFIGS = (
    "rules",
    "llm_raw",
    "llm_gated_fallback",
    "ablation_no_schema",
    "ablation_no_priors",
    "ablation_no_memory",
)


def _load_scenarios(suite: str) -> list[dict]:
    items: list[dict] = []
    if suite in ("built_in", "all"):
        for sc in json.loads((DATA_DIR / "scenarios.json").read_text()):
            entry = dict(sc)
            entry["_suite"] = "built_in"
            items.append(entry)
    if suite in ("custom", "all"):
        for sc in json.loads(CUSTOM_SCENARIOS_PATH.read_text()):
            entry = dict(sc)
            entry["_suite"] = "custom"
            items.append(entry)
    return items


def _load_priors() -> dict[str, dict]:
    return {e["id"]: e for e in json.loads((DATA_DIR / "prior_experiences.json").read_text())}


def _make_mock_chat_fn(sc_id: str, rules_action: dict):
    """Deterministic scripted stand-in for offline plumbing checks (never real accuracy)."""
    reply = json.dumps(
        {
            "action": rules_action,
            "reason": f"[MOCK stand-in] echoing rules action for {sc_id}",
            "confidence": 0.5,
            "unknowns": ["mocked_reply"],
        }
    )
    return MockLLM([reply, reply])


def _run_raw_llm(
    sc: dict,
    priors: list[dict],
    chat_fn,
    *,
    model: str,
    use_schema: bool,
    chat_kwargs: dict,
) -> dict:
    """Single-shot LLM proposal with NO retry gate and NO fallback to rules."""
    norm_obs = normalize_observation(sc["current_observation"])
    norm_mem = normalize_memory(sc["current_run_memory"])
    mission = parse_mission(sc["instruction"])
    ctx = extract_context(norm_obs, norm_mem, mission, prior_experiences=priors)
    prompt = build_decision_prompt(sc["instruction"], norm_obs, mission, ctx)
    schema_arg = LLMProposal.model_json_schema() if use_schema else None

    t0 = time.perf_counter()
    raw_error: str | None = None
    schema_valid = False
    action: dict | None = None
    reason = ""
    confidence = None
    unknowns: list[str] = []

    try:
        raw = chat_fn(prompt, model=model, schema=schema_arg, **chat_kwargs)
        parsed = parse_json(raw) if isinstance(raw, str) else None
        if parsed is None:
            raw_error = "invalid_json"
        else:
            proposal, val_errs = validate_llm_proposal(parsed)
            if val_errs:
                raw_error = "; ".join(val_errs)
            else:
                schema_valid = True
                dump = proposal.model_dump()
                action = dump["action"]
                reason = dump["reason"]
                confidence = dump["confidence"]
                unknowns = dump["unknowns"]
    except Exception as exc:
        raw_error = str(exc)

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "source": "llm_raw",
        "action": action,
        "reason": reason,
        "confidence": confidence,
        "unknowns": unknowns,
        "attempts": 1,
        "schema_valid_attempts": 1 if schema_valid else 0,
        "total_attempts": 1,
        "elapsed_s": elapsed_s,
        "raw_error": raw_error,
        "retry_errors_in": [[]],
        "attempt_errors": [[] if schema_valid else [raw_error or "invalid"]],
    }


def _evaluate_config_on_scenario(
    config: str,
    sc: dict,
    priors_by_id: dict[str, dict],
    rules_out: dict,
    *,
    model: str,
    timeout: float,
    host: str | None,
    use_mock: bool,
) -> dict:
    full_priors = [priors_by_id[i] for i in sc["prior_experience_ids"]]
    chat_kwargs: dict = {} if use_mock else {"timeout": timeout}
    if host is not None and not use_mock:
        chat_kwargs["host"] = host

    if config == "rules":
        out = rules_out
        rec = {
            "source": "rules",
            "action": out["action"],
            "reason": out["reason"],
            "confidence": out["confidence"],
            "unknowns": out["unknowns"],
            "attempts": 0,
            "schema_valid_attempts": 0,
            "total_attempts": 0,
            "elapsed_s": 0.0,
            "raw_error": None,
            "retry_errors_in": [],
            "attempt_errors": [],
        }
    elif config == "llm_raw":
        chat_fn = _make_mock_chat_fn(sc["id"], rules_out["action"]) if use_mock else ollama_chat
        rec = _run_raw_llm(
            sc, full_priors, chat_fn, model=model, use_schema=True, chat_kwargs=chat_kwargs
        )
    else:
        use_schema = config != "ablation_no_schema"
        priors_arg = [] if config == "ablation_no_priors" else full_priors
        memory_arg = [] if config == "ablation_no_memory" else sc["current_run_memory"]
        chat_fn = _make_mock_chat_fn(sc["id"], rules_out["action"]) if use_mock else ollama_chat
        llm_fn = make_llm_fn(chat_fn, model=model, use_schema=use_schema, **chat_kwargs)

        t0 = time.perf_counter()
        out = decide(
            sc["instruction"],
            sc["current_observation"],
            priors_arg,
            memory_arg,
            llm_fn=llm_fn,
            mode="llm",
        )
        elapsed_s = round(time.perf_counter() - t0, 2)
        total_attempts = len(llm_fn.history)
        schema_valid_attempts = sum(
            1 for h in llm_fn.history if h.get("raw_reply") is not None and not h["validation_errors"]
        )
        rec = {
            "source": out["source"],
            "action": out["action"],
            "reason": out["reason"],
            "confidence": out["confidence"],
            "unknowns": out["unknowns"],
            "attempts": total_attempts,
            "schema_valid_attempts": schema_valid_attempts,
            "total_attempts": total_attempts,
            "elapsed_s": elapsed_s,
            "raw_error": None,
            "retry_errors_in": [h["errors_in"] for h in llm_fn.history],
            "attempt_errors": [h["validation_errors"] for h in llm_fn.history],
        }

    # Always score against TRUE observation, instruction, and memory
    action = rec["action"]
    if action is None:
        fmt_problems = [rec["raw_error"] or "no valid action returned"]
        rule_problems: list[str] = []
        exact_match = False
        action_name_match = False
    else:
        fmt_problems = check_format(action, sc["current_observation"])
        rule_problems = check_rules(
            action, sc["current_observation"], sc["instruction"], sc["current_run_memory"]
        )
        exact_match = action == rules_out["action"]
        action_name_match = action.get("action") == rules_out["action"].get("action")

    rec.update(
        {
            "config": config,
            "scenario_id": sc["id"],
            "suite": sc["_suite"],
            "rules_action": rules_out["action"],
            "exact_match": exact_match,
            "action_name_match": action_name_match,
            "format_problems": fmt_problems,
            "rule_problems": rule_problems,
        }
    )
    return rec


def _summarize_rows(config: str, rows: list[dict]) -> dict:
    total = len(rows)
    fmt_viol = sum(1 for r in rows if r["format_problems"])
    rule_viol = sum(1 for r in rows if r["rule_problems"])
    any_viol = sum(1 for r in rows if r["format_problems"] or r["rule_problems"])
    first_try = sum(1 for r in rows if r["source"] == "llm" and r["attempts"] == 1)
    retry_fixed = sum(1 for r in rows if r["source"] == "llm" and r["attempts"] == 2)
    fallbacks = sum(1 for r in rows if r["source"] == "fallback")
    exact_matches = sum(1 for r in rows if r["exact_match"])
    llm_only = [r for r in rows if r["source"] in ("llm", "llm_raw")]
    llm_only_exact = sum(1 for r in llm_only if r["exact_match"])
    type_matches = sum(1 for r in rows if r["action_name_match"])
    total_attempts = sum(r["total_attempts"] for r in rows)
    schema_valid = sum(r["schema_valid_attempts"] for r in rows)
    total_time = round(sum(r["elapsed_s"] for r in rows), 2)
    avg_time = round(total_time / total, 2) if total else 0.0
    return {
        "config": config,
        "total": total,
        "first_try_llm": first_try,
        "retry_fixed_llm": retry_fixed,
        "fallbacks": fallbacks,
        "schema_valid_attempts": schema_valid,
        "total_attempts": total_attempts,
        "format_violations": fmt_viol,
        "rule_violations": rule_viol,
        "total_violations": any_viol,
        "exact_match_vs_rules": exact_matches,
        "llm_only_exact_match": llm_only_exact,
        "llm_only_count": len(llm_only),
        "action_type_match_vs_rules": type_matches,
        "total_time_s": total_time,
        "avg_time_s": avg_time,
    }


def _format_table(summaries: list[dict]) -> str:
    header = (
        f"{'Config':<20} {'N':>3} {'SchemaOK':>9} {'1st/Ret/FB':>10} "
        f"{'FmtV':>4} {'RuleV':>5} {'AnyV':>4} {'Exact':>7} {'LLMOnly':>7} {'AvgS':>5}"
    )
    lines = [header, "-" * len(header)]
    for s in summaries:
        schema_str = f"{s['schema_valid_attempts']}/{s['total_attempts']}" if s["total_attempts"] else "n/a"
        frf = (
            f"{s['first_try_llm']}/{s['retry_fixed_llm']}/{s['fallbacks']}"
            if s["config"] not in ("rules", "llm_raw")
            else "-"
        )
        llm_only_str = f"{s['llm_only_exact_match']}/{s['llm_only_count']}" if s["llm_only_count"] else "n/a"
        lines.append(
            f"{s['config']:<20} {s['total']:>3} {schema_str:>9} {frf:>10} "
            f"{s['format_violations']:>4} {s['rule_violations']:>5} {s['total_violations']:>4} "
            f"{s['exact_match_vs_rules']:>3}/{s['total']:<3} {llm_only_str:>7} {s['avg_time_s']:>5.1f}"
        )
    return "\n".join(lines)


def _format_markdown(summaries: list[dict], meta: dict) -> str:
    mode_note = " (MOCK stand-in — NOT real model accuracy)" if meta.get("mock") else ""
    lines = [
        f"# Track 2 Ablation Table{mode_note}",
        "",
        f"- **Model:** `{meta['model']}`",
        f"- **Suite:** `{meta['suite']}` (`{meta['scenario_count']}` scenarios)",
        "",
        "| Config | N | Schema Valid | 1st / Retry / Fallback | Fmt Viol | Rule Viol | Any Viol | Exact vs Rules | LLM-Only Exact | Avg s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        schema_str = f"{s['schema_valid_attempts']}/{s['total_attempts']}" if s["total_attempts"] else "n/a"
        frf = (
            f"{s['first_try_llm']}/{s['retry_fixed_llm']}/{s['fallbacks']}"
            if s["config"] not in ("rules", "llm_raw")
            else "—"
        )
        llm_only_str = f"{s['llm_only_exact_match']}/{s['llm_only_count']}" if s["llm_only_count"] else "n/a"
        lines.append(
            f"| `{s['config']}` | {s['total']} | {schema_str} | {frf} | "
            f"{s['format_violations']} | {s['rule_violations']} | {s['total_violations']} | "
            f"{s['exact_match_vs_rules']}/{s['total']} | {llm_only_str} | {s['avg_time_s']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def run_evaluation(
    *,
    configs: list[str],
    suite: str,
    model: str,
    timeout: float,
    host: str | None,
    use_mock: bool,
) -> dict:
    scenarios = _load_scenarios(suite)
    priors_by_id = _load_priors()

    if use_mock:
        print("WARNING: Running with --mock (scripted MockLLM stand-in; NOT real model results).")

    print(f"Evaluating {len(configs)} configs on suite={suite!r} ({len(scenarios)} scenarios), model={model!r}")
    all_rows: list[dict] = []
    summaries: list[dict] = []

    for config in configs:
        cfg_rows: list[dict] = []
        for sc in scenarios:
            full_priors = [priors_by_id[i] for i in sc["prior_experience_ids"]]
            rules_out = decide(
                sc["instruction"],
                sc["current_observation"],
                full_priors,
                sc["current_run_memory"],
            )
            row = _evaluate_config_on_scenario(
                config,
                sc,
                priors_by_id,
                rules_out,
                model=model,
                timeout=timeout,
                host=host,
                use_mock=use_mock,
            )
            cfg_rows.append(row)
        summaries.append(_summarize_rows(config, cfg_rows))
        all_rows.extend(cfg_rows)
        print(f"  completed {config:<20} (violations={summaries[-1]['total_violations']}/{summaries[-1]['total']})")

    meta = {
        "model": model,
        "suite": suite,
        "scenario_count": len(scenarios),
        "timeout_s": timeout,
        "mock": use_mock,
        "configs": configs,
    }
    print("\n" + _format_table(summaries))

    by_suite: dict[str, list[dict]] = {}
    if suite == "all":
        for st in ("built_in", "custom"):
            st_summaries = [
                _summarize_rows(cfg, [r for r in all_rows if r["config"] == cfg and r["suite"] == st])
                for cfg in configs
            ]
            by_suite[st] = st_summaries
            print(f"\n[{st} breakdown]")
            print(_format_table(st_summaries))

    return {"meta": meta, "summaries": summaries, "by_suite": by_suite, "results": all_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Combined Track 2 ablation evaluation harness.")
    parser.add_argument(
        "--suite",
        choices=("built_in", "custom", "all"),
        default="all",
        help="Scenario suite to evaluate (default: all)",
    )
    parser.add_argument(
        "--configs",
        default=",".join(ALL_CONFIGS),
        help=f"Comma-separated configs (default: {','.join(ALL_CONFIGS)})",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-call timeout in seconds (default: 60)")
    parser.add_argument("--host", default=None, help="Optional Ollama host URL")
    parser.add_argument("--mock", action="store_true", help="Use scripted MockLLM stand-in for offline check")
    parser.add_argument("--out", default=None, help="Optional JSON report output path")
    parser.add_argument("--md-out", default=None, help="Optional Markdown ablation table output path")
    args = parser.parse_args()

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [c for c in configs if c not in ALL_CONFIGS]
    if unknown:
        raise SystemExit(f"Unknown config(s): {unknown}. Valid: {list(ALL_CONFIGS)}")

    report = run_evaluation(
        configs=configs,
        suite=args.suite,
        model=args.model,
        timeout=args.timeout,
        host=args.host,
        use_mock=args.mock,
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        print(f"\nSaved JSON report to {out_path}")

    if args.md_out:
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(_format_markdown(report["summaries"], report["meta"]))
        print(f"Saved Markdown table to {md_path}")


if __name__ == "__main__":
    main()
