# AI use

AI use is required in Round 1. Build your track with an AI coding agent. We judge how well you
directed and checked it, not whether it wrote the code. Your raw logs, agent instructions and
setup go in `agent/` (see `agent/SETUP.md`). This page is the short summary.

| agent and model | what you used it for | which files / parts |
|---|---|---|
| Antigravity (exact UI model name(s): *[fill in per session]*) | Workspace audit, reading-list research, design Q&A, setting up `AGENTS.md` and templates, implementing the Track 2 pipeline/tests/harness/live agent, debugging failures, running offline and live checks, and drafting docs | `AGENTS.md`, `round1/track2_decision/starter/{decision.py,schemas.py,llm.py,live_agent.py}`, `tests/*`, `DEVLOG.md`, `DECISIONS.md`, `README.md`, `writeup.md`, `agent/SETUP.md` |
| Local Ollama (`qwen2.5:3b`, not a coding agent) | Real small-LLM evaluation against the rules baseline and inside `CurioEnv` | `tests/results/eval_qwen2.5_3b_all.{json,md}`, `tests/results/live_llm_trace_before_fixes.json`, `tests/results/live_llm_trace_after_fixes.json` |

How you split the work before handing it to the agent:
- Before writing code, I locked down the big choices in a Q&A session: rules-first pipeline with a labelled `MockLLM` and optional local Ollama, Pydantic v2.12+ (for Python 3.14), safe abstention on `s6`, keeping `live_agent.py` isolated from `layouts/*.json`, and putting hard rules in `AGENTS.md`.
- From there I split the build into small pieces instead of one huge prompt: schemas/normalizers/parser/`check_rules` first, then `rules_decide` and the 11 demos, then `llm.py` and `MockLLM`, then the 12 harder custom scenarios (`tests/custom_scenarios.json`) and 6-config ablation harness (`tests/evaluate.py`), then `live_agent.py`, and finally real Ollama runs, bug fixes, and write-up.
- Whenever the agent's sandbox couldn't reach localhost Ollama (or when I wanted to inspect real model outputs myself), I ran `ollama`, `evaluate.py`, and verification commands directly in PowerShell and fed the results back.

One thing the agent got wrong, and how you caught it:
- The clearest bug was in `tests/evaluate.py`: `schema_valid_attempts` only checked `not h["validation_errors"]`, without checking `h.get("raw_reply") is not None`. When Ollama raised a connection `RuntimeError` before returning text, the table reported `46/46` schema-valid attempts (`22/22` in the sandboxed run) even though every gated case had actually fallen back. Inspecting the raw JSON caught the mismatch right away, and it's fixed by requiring `h.get("raw_reply") is not None`.
- Two bugs also showed up in `starter/live_agent.py` during actual runs: v1 looped `RETURN` at `L0` until hitting 60 actions (fixed by checking `curr_loc == start_loc` first, dropping it to `11`), and the visited-move redirect used `allow_explore=False`, which steered the live LLM run straight into kitchen `L3` before `L1` had been explored (caught in `tests/results/live_llm_trace_before_fixes.json`, fixed with `allow_explore=True` plus an explore-before-unknown-move guard).

One part you wrote or rewrote fully yourself, and why:
- *[Fill this in honestly yourself — name the exact part you wrote, ran, or rewrote on your own (e.g., edits you make to `writeup.md`, a test case, or a command/check you wrote) and why. Don't claim code the agent wrote.]*

If you used a mock instead of a real model (Decision track), say which behaviour you tested without one:
- `MockLLM` is used only in `tests/test_llm.py` and `tests/evaluate.py --mock` to test plumbing deterministically without a model running: malformed JSON retry-once recovery, rejecting a spoofed `"source"` field, falling back cleanly after two bad proposals or offline `RuntimeError`s, `x4` prompt-injection rejection + retry, and end-to-end harness wiring.
- Real model evaluation was run separately with local Ollama `qwen2.5:3b` (`tests/results/eval_qwen2.5_3b_all.{json,md}` and `tests/results/live_llm_trace_*.json`) and is never mixed with `MockLLM` numbers.
