# Curio Round 1 — Track 2 (Decision)

Submission repository for **Curio Round 1**, Track 2 (`round1/track2_decision`).

- **Chosen track:** `02 / decision` (`round1/track2_decision`)
- **Python version:** `3.14.4` tested (`3.10+` minimum; `pydantic>=2.12.0` required on Python 3.14)
- **Model/tool choice:** Rules-first modular Python pipeline (`decision.py`) + Pydantic v2 schemas (`schemas.py`) + deterministic SayCan-style gate (`check_format()` / `check_rules()` + retry-once + fallback) + optional local **Ollama** (`qwen2.5:3b`, `temperature=0`, JSON-schema constrained decoding) + clearly labelled **`MockLLM`** for offline unit/plumbing tests only.

## Installation

Run from the repository root (`Curio_Recruitment_Kit/`):

```powershell
python -m pip install -r requirements.txt
python smoke_test.py
```

`requirements.txt` installs `pillow>=10.0`, `pydantic>=2.12.0`, and `pytest>=8.0`. No LLM server is required for the default `rules` mode, demos, or pytest suite.

### Optional: local Ollama setup (for real `mode="llm"` runs)

```powershell
# Install Ollama from https://ollama.com/download, then:
ollama pull qwen2.5:3b    # ~1.9 GB (or: ollama pull gemma3:1b if RAM is tight)
python -m pip install "ollama>=0.4"
```

Start the Ollama app (or run `ollama serve` in a separate terminal) before running live LLM commands.

---

## Run Commands & Working Directories

### 1. Required + optional Track 2 demos (`rules` mode, no Ollama needed)

Working directory: `round1/track2_decision/`

```powershell
cd round1/track2_decision
python starter/run_demos.py
```

Generates `round1/track2_decision/outputs/demo_*.json` for all `7` required scenarios (`s1`–`s7`) and `4` optional stretch scenarios (`x1`, `x3`, `x4`, `x5`). Current status: **`11/11` `ok`**, **`0` `format_problems`**.

### 2. Automated test suite

Working directory: repository root (`Curio_Recruitment_Kit/`)

```powershell
pytest -q tests
```

*(Pass `tests` explicitly so pytest doesn't collect the kit's top-level `smoke_test.py`, which calls `sys.exit()` on import.)*

Covers schemas, normalizers, mission parsing, context extraction, `check_rules()` (including Rule 3b `all_explored`), `decide()`, `llm.py` (`MockLLM` + mocked Ollama client), and `live_agent.py` (including static no-`layouts` isolation and anti-loop/safety guards). Current status: **`100 passed`**.

*(On Windows sandboxes where default `%TEMP%` cleanup hits `PermissionError`, pass `--basetemp=.pytest_cache/tmp_run`.)*

### 3. Combined evaluation & 6-config ablation harness (`tests/evaluate.py`)

Working directory: repository root (`Curio_Recruitment_Kit/`)

- **Offline plumbing check (`MockLLM` — NOT real model accuracy):**
  ```powershell
  python tests/evaluate.py --mock --suite all
  ```
- **Real local Ollama ablation (`23` scenarios = `11` built-in + `12` custom):**
  ```powershell
  python tests/evaluate.py --model qwen2.5:3b --suite all --out runs/eval_qwen2.5_3b_all.json --md-out runs/eval_qwen2.5_3b_all.md
  ```
- Optional flags: `--suite {built_in,custom,all}`, `--configs rules,llm_raw,llm_gated_fallback,ablation_no_schema,ablation_no_priors,ablation_no_memory`, `--timeout 60`, `--host <url>`.
- Note: `--md-out` saves the combined table; per-suite (`built_in` / `custom`) breakdowns print to stdout and are saved under `by_suite` in `--out`.

### 4. Built-in 11-scenario LLM benchmark (`tests/benchmark_llm.py`)

Working directory: repository root (`Curio_Recruitment_Kit/`)

```powershell
python tests/benchmark_llm.py --model qwen2.5:3b --timeout 60 --out runs/benchmark_qwen2.5_3b.json
```

### 5. Live simulator runs (`run_agent.py` + `starter/live_agent.py`)

Working directory: repository root (`Curio_Recruitment_Kit/`)

- **Default `rules` mode (clean / noisy / persistence):**
  ```powershell
  python run_agent.py --layout layouts/practice.json --agent round1/track2_decision/starter/live_agent.py --noise clean --seed 0 --run-dir runs/live_clean
  python run_agent.py --layout layouts/practice.json --agent round1/track2_decision/starter/live_agent.py --noise noisy --seed 0 --run-dir runs/live_noisy
  python run_agent.py --layout layouts/practice.json --agent round1/track2_decision/starter/live_agent.py --memory-out runs/mem.json --run-dir runs/live_mem_1
  python run_agent.py --layout layouts/practice.json --agent round1/track2_decision/starter/live_agent.py --memory-in runs/mem.json --memory-out runs/mem.json --run-dir runs/live_mem_2
  ```
- **Random baseline (for comparison):**
  ```powershell
  python run_agent.py --layout layouts/practice.json --agent example_agents/random_agent.py --run-dir runs/random_baseline
  ```
- **Live local Ollama mode (`CURIO_MODE=llm`, configured via env vars since `run_agent.py` calls `Agent()` with no args):**
  ```powershell
  $env:CURIO_MODE = "llm"
  $env:CURIO_MODEL = "qwen2.5:3b"
  $env:CURIO_OLLAMA_TIMEOUT = "120"   # optional; default is 60
  python run_agent.py --layout layouts/practice.json --agent round1/track2_decision/starter/live_agent.py --run-dir runs/live_llm
  ```
  *(In bash: `CURIO_MODE=llm CURIO_MODEL=qwen2.5:3b CURIO_OLLAMA_TIMEOUT=120 python run_agent.py ...`)*

---

## Committed Results Snapshot

Raw simulator logs in `runs/` are gitignored; key verified real-model artifacts are preserved under `tests/results/`:

- [eval_qwen2.5_3b_all.md](tests/results/eval_qwen2.5_3b_all.md) / [eval_qwen2.5_3b_all.json](tests/results/eval_qwen2.5_3b_all.json) — real `qwen2.5:3b` 6-config ablation (`23` scenarios: `llm_raw` `23/23` schema-valid yet `14/23` violations → `llm_gated_fallback` `0/23` violations, `9` 1st-try / `7` retry / `7` fallback, `12/23` exact vs. rules, `5/16` LLM-only exact; `ablation_no_schema` `0/46` schema-valid; `ablation_no_memory` `6/23` rule violations scored against true memory).
- [live_llm_trace_before_fixes.json](tests/results/live_llm_trace_before_fixes.json) — `CURIO_MODE=llm` before anti-loop/explore-before-move guards (`14` actions, `entered_restricted_area: true`).
- [live_llm_trace_after_fixes.json](tests/results/live_llm_trace_after_fixes.json) — `CURIO_MODE=llm` after guards (`21` actions, `entered_restricted_area: false`, `doorways_seen_not_entered: ["L3"]`, Rule 3b safe stop on `step=20`, `num_predict=256`, `CURIO_OLLAMA_TIMEOUT=120`).
- Live `rules` mode on `layouts/practice.json` (clean & noisy seeds `0–2`, plus `--memory-out`/`--memory-in`): **`11` actions**, `target_identified=true`, `evidence_saved=true`, `wrong_pictures=[]`, `returned_to_start=true`, `entered_restricted_area=false`, `repeated_failed_actions=0` (vs. `random_agent.py`: `60` actions, `target_identified=false`, `entered_restricted_area=true`).

---

## Interface changes

All starter signatures remain backward-compatible with `docs/interface_contract.md` and `run_agent.py`:

- `decide(instruction, current_observation, prior_experiences, current_run_memory, *, llm_fn=None, mode='rules')` — added optional keyword-only `llm_fn` and `mode`. Calling with the original 4 positional arguments runs deterministic `rules` mode unchanged. Every return dict includes `action`, `reason`, `confidence` (`0.0–1.0`), `unknowns`, and trusted `source` (`"rules"`, `"llm"`, or `"fallback"`).
- `check_rules(action, observation, mission, current_run_memory, *, context=None)` — added optional keyword-only `context` reuse parameter, plus **Rule 3b**: rejects non-`STOP_AND_REPORT` actions when `memory_flags["all_explored"]` is true and `not has_photo` (leaving post-photo `RETURN` legal).
- `parse_mission(instruction: str) -> dict`, `check_format(action, observation)`, `parse_json(text)` — signatures unchanged.
- `round1/track2_decision/starter/schemas.py` — added strict Pydantic v2 models including `LLMProposal` (discriminated action union, `extra="forbid"`, intentionally excludes `source` to prevent spoofing).
- `round1/track2_decision/starter/llm.py`:
  - `ollama_chat(prompt, model='qwen2.5:3b', schema=None, *, timeout=30.0, host=None, num_predict=None) -> str` — added `DEFAULT_MODEL = "qwen2.5:3b"`, JSON-schema/Pydantic `format` handling, `Client(timeout=...)`, `temperature=0`, optional `num_predict` cap (omitted when `None` for compatibility), and `RuntimeError` wrapping.
  - `build_decision_prompt(instruction, observation, mission, context, errors=None) -> str` — compact JSON-safe prompt framing scene signs/notes as untrusted data and appending gate/schema errors on retry.
  - `make_llm_fn(chat_fn=ollama_chat, *, model='qwen2.5:3b', use_schema=True, **chat_kwargs)` — adapts `chat_fn` to `decide()`, validates strictly against `LLMProposal`, and logs attempt history in `llm_fn.history`.
  - `MockLLM(replies)` — keeps starter signature; adds `prompts`/`calls` inspection and raising scripted `Exception` entries.
- `round1/track2_decision/starter/live_agent.py` — new `Agent` wrapper compatible with `run_agent.py`'s no-arg `mod.Agent()` (`reset`, `act`, `load`, `save`). Optional env vars: `CURIO_MODE` (`rules`|`llm`, default `rules`), `CURIO_MODEL` (default `qwen2.5:3b`), `CURIO_OLLAMA_TIMEOUT` (default `60`).

---

## Repository Map (Track 2)

| Path | Purpose |
|---|---|
| `round1/track2_decision/starter/decision.py` | Normalizers, mission parser, context extractor, 9-rung rules ladder, `check_format()`, `check_rules()` (incl. Rule 3b), `decide()` |
| `round1/track2_decision/starter/schemas.py` | Strict Pydantic v2 schemas (`LLMProposal`, action union) |
| `round1/track2_decision/starter/llm.py` | Prompt builder, hardened `ollama_chat()`, `MockLLM`, `make_llm_fn()` |
| `round1/track2_decision/starter/live_agent.py` | Embodied `CurioEnv` wrapper (glimpse cache, walked-edge BFS, anti-loop & explore-before-move guards, persistence) |
| `round1/track2_decision/outputs/demo_*.json` | Generated outputs for all 7 required + 4 optional scenarios (`11/11` `ok`) |
| `tests/custom_scenarios.json` | 12 harder custom scenarios (`c01`–`c12`) |
| `tests/evaluate.py` | 6-config ablation harness (`built_in`, `custom`, `all`) |
| `tests/benchmark_llm.py` | Single-config Ollama vs. rules benchmark on `scenarios.json` |
| `tests/test_*.py` | `100` pytest tests covering all Track 2 modules |
| `tests/results/` | Tracked real `qwen2.5:3b` ablation report and live LLM traces |
| `AI_USE.md`, `AGENTS.md`, `agent/` | Development log, architecture decisions, AI usage summary, agent rules, setup & logs |

---

## Known Limitations

### Known technical limitations
- In live `CURIO_MODE=llm` (`task-218`), `qwen2.5:3b` repeatedly proposed `INSPECT(d0)` in `L5` instead of `TAKE_PICTURE(d0)` (and exhibited a reason-vs-action mismatch in `L2`); the anti-repeat-`INSPECT` guard prevented an infinite loop and avoided kitchen `L3`, but walked past `L5` instead of silently overriding target selection.
- `qwen2.5:3b` still shows spatial direction/glimpse key-binding swaps (`x5`, `c08`) and retry over-correction (`x4`).
- `rules_decide()` matches target labels literally and misses `"mug"` in `c10` despite `exp_019`; `all_explored` detection relies on `_ALL_EXPLORED_RE` phrasing in memory notes.
- Local `qwen2.5:3b` throughput varied across runs (`~3.1–6.2s` warm in `evaluate.py` and `task-218`, vs. `~4.6–5.3 tok/s` under slowdown in earlier runs that motivated `num_predict=256` and `CURIO_OLLAMA_TIMEOUT`).

---

*Original kit files (`curio_env/`, `layouts/`, `docs/interface_contract.md`, `round1/track1_memory/`, `round1/track3_spatial/`, `round1/common/`, `example_agents/`, `run_agent.py`, `smoke_test.py`) are left unmodified.*
