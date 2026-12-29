# AI use

AI use is required in Round 1. Build your track with an AI coding agent. We judge how well you
directed and checked it, not whether it wrote the code. Your raw logs, agent instructions and
setup go in `agent/` (see `agent/SETUP.md`). This page is the short summary.

| agent and model | what you used it for | which files / parts |
|---|---|---|
| Antigravity (Gemini) | Workspace | `AGENTS.md`, `round1/track2_decision/starter/{decision.py,schemas.py,llm.py,live_agent.py}`, `tests/*`, some parts of writeup and README.md |
| Local Ollama (`qwen2.5:3b`) | Real small-LLM evaluation against the rules baseline and inside `CurioEnv` | `tests/results/eval_qwen2.5_3b_all.{json,md}`, `tests/results/live_llm_trace_before_fixes.json`, `tests/results/live_llm_trace_after_fixes.json` |

How you split the work before handing it to the agent:
- I actually had to understand all the details of the task, which i couldn't on my own so for it, i used ai. Once i was done with understanding the basic structure of the program, I decided to break the work into 3 main parts: 1. Rules-only decider, 2. MockLLM, 3. real LLM (Ollama) testing

- For implementing rules-only decider: first i had to accept and 'normalize' the input from different places like 'scenarios.json' and 'CurioEnv' to understand the current situation in which robot is currently present. After which these inputs will be passed to a function that can connect them to give a 'context'( goal, constraints, etc. ), which in this case is 'extract_context'. 

- From there I split the build into small pieces instead of one huge prompt: schemas/normalizers/parser/`check_rules` first, then `rules_decide` and the 11 demos, then `llm.py` and `MockLLM`, then the 12 harder custom scenarios (`tests/custom_scenarios.json`) and 6-config ablation harness (`tests/evaluate.py`), then `live_agent.py`, and finally real Ollama runs, bug fixes, and write-up.

One thing the agent got wrong, and how you caught it:
- The clearest bug was in `tests/evaluate.py`: `schema_valid_attempts` only checked `not h["validation_errors"]`, without checking `h.get("raw_reply") is not None`. When Ollama raised a connection `RuntimeError` before returning text, the table reported `46/46` schema-valid attempts (`22/22` in the sandboxed run) even though every gated case had actually fallen back. Inspecting the raw JSON caught the mismatch right away, and it's fixed by requiring `h.get("raw_reply") is not None`.

One part you wrote or rewrote fully yourself, and why:
- To be honest, I didn't hand-write the core Python modules from scratch. What I handled directly myself was executing and checking the real local Ollama runs in PowerShell (`tests/evaluate.py` built-in sanity check, full 23-scenario ablation, and JSON source/error verification), supplying the actual submission guideline and checking docs against it, deciding which failures to fix versus leave exposed honestly (such as fixing the live loops and kitchen-entry bug while keeping the `L5` over-inspection unpatched in `live_agent.py`), and reviewing/committing changes step by step.

If you used a mock instead of a real model (Decision track), say which behaviour you tested without one:
- `MockLLM` is used only in `tests/test_llm.py` and `tests/evaluate.py --mock` to test plumbing deterministically without a model running: malformed JSON retry-once recovery, rejecting a spoofed `"source"` field, falling back cleanly after two bad proposals or offline `RuntimeError`s, `x4` prompt-injection rejection + retry, and end-to-end harness wiring.

- Real model evaluation was run separately with local Ollama `qwen2.5:3b` (`tests/results/eval_qwen2.5_3b_all.{json,md}` and `tests/results/live_llm_trace_*.json`) and is never mixed with `MockLLM` numbers.
