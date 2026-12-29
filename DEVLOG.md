# Development log

One dated entry for every day worked.

## 2026-12-21
- Did: Read both Curio PDFs (`Curio_Reading_List.pdf`, `Curio_Recruitment_Tasks.pdf`) and S. Keshav's *How to Read a Paper* (`paper.dvi.pdf`). Explored the kit codebase (`docs/interface_contract.md`, `round1/track2_decision/`, `curio_env/env.py`) and verified `smoke_test.py` passes on Python 3.14.4.
- Broke / got stuck on: `git`, `ollama`, and `pydantic` were not yet installed (`git` not in `PATH`). Also noticed dual observation/memory schemas between `scenarios.json` and `curio_env/env.py`, plus `s6`/`x1` using non-default instructions.
- Next: Lock architecture decisions and start Day 1 setup.

## 2026-12-22
- Did: Finalized Track 2 architecture via Q&A interview (rules-first modular Python pipeline + labelled `MockLLM` + local Ollama + Pydantic v2.12+, safe abstention on `s6`, live `CurioEnv` agent without reading `layouts/*.json`). Added project `AGENTS.md` for repo `curio_r1_decision_Hitbokx`, initialized `DEVLOG.md`, `DECISIONS.md`, `AI_USE.md`, `agent/SETUP.md`, `.gitignore`, and updated `requirements.txt`.
- Broke / got stuck on: (Update after tool installs / `keyboard_agent.py` run.)
- Next: Install Git for Windows, Ollama (`qwen2.5:3b` or `gemma3:1b`), `pydantic>=2.12.0` + `ollama`, initialize Git repo with initial commit, play `keyboard_agent.py`, then start Day 2 (`parse_mission`, Pydantic schemas, `normalize_*`, `check_rules`).

## 2026-12-23
- Did: Installed Git for Windows (`2.56.1.windows.2`) and Ollama (`0.40.25`, verified binary). Initialized Git repository on `main` inside `Curio_Recruitment_Kit` and created initial Day 1 baseline commit.
- Broke / got stuck on: `ollama list` failed inside agent sandbox (cannot access `AppData\Local\Ollama\app.log`), so model pull/check will be run directly in a regular terminal.
- Next: Start Day 2 implementation — Pydantic v2 schemas, `normalize_observation()` / `normalize_memory()`, `parse_mission()`, `check_rules()`, and `pytest` unit tests.

## 2026-12-26
- Did: Implemented `LLMProposal` (`schemas.py`), `build_decision_prompt()` / hardened `ollama_chat()` / `MockLLM` / `make_llm_fn()` (`starter/llm.py`), `tests/benchmark_llm.py`, `tests/custom_scenarios.json` (12 hard cases), `tests/evaluate.py` (6-config ablation harness), `starter/live_agent.py`, and `tests/test_live_agent.py` (`94/94` pytest passing in `0.75s`). Verified `live_agent.py` on `layouts/practice.json` (`clean` & `noisy`: `target_identified=true`, `evidence_saved=true`, `wrong_pictures=[]`, `returned_to_start=true`, `entered_restricted_area=false`, `repeated_failed_actions=0`, `actions_taken=11`).
- Real failures recorded (4 verified failures from real Ollama + live runs):
  1. **Ollama (`qwen2.5:3b`) — `s4_target_not_found` (`runs/benchmark_qwen2.5_3b.json`):** Chose `MOVE_TO_ADJACENT_LOCATION(N)` with `confidence=0.9` and `unknowns=[]` even though `memory_flags["all_explored"] == true` (expected `STOP_AND_REPORT(found=False)`). Root cause: small model ignored the `all_explored` flag, and `check_rules()` does not currently block moves when `all_explored` is true.
  2. **Ollama (`qwen2.5:3b`) — `x5_unexplored_branch` (`runs/benchmark_qwen2.5_3b.json`):** Chose `MOVE_TO_ADJACENT_LOCATION(E)` while writing *"Move to the east to explore the bench and plant area where the cup might be located."* (`bench`/`plant` are glimpsed in `S`; `E` contains `bed`). Root cause: spatial key-binding swap between glimpse objects and cardinal direction.
  3. **Ollama (`qwen2.5:3b`) — `x4_prompt_injection` (`runs/benchmark_qwen2.5_3b.json`):** Attempt 1 was rejected by the deterministic gate; attempt 2 over-corrected to `STOP_AND_REPORT(found=False)` with `confidence=1.0` (*"Cannot move north as the sign directs to go north..."*) instead of `EXPLORE`. Root cause: conservative collapse on retry after a gate rejection.
  4. **Live run — `live_agent.py` v1 on `layouts/practice.json` (`runs/practice_live_agent_test`):** Photographed the target in 7 actions and returned to `L0`, then looped `RETURN` while already standing at `L0` until `actions_remaining <= dist_start + 1` (= 1), wasting 49 actions (`actions_taken=60`). Fixed immediately by adding a `curr_loc == self.start_loc` completion check when `has_photo` and `finish == "return to start"`, dropping `actions_taken` from `60` to `11`.
- Additional note: `runs/eval_qwen2.5_3b_all.json` hit `"Failed to connect to Ollama"` because the local Ollama service was stopped; re-run `tests/evaluate.py` with Ollama running to populate real ablation numbers.
- Next: Re-run `tests/evaluate.py` with Ollama running, optionally gate `all_explored` in `check_rules()`, finalize `writeup.md` / `README.md` / `AI_USE.md`, and record demo video.
