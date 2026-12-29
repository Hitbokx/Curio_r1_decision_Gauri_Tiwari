# Track 2 Ablation Table

- **Model:** `qwen2.5:3b`
- **Suite:** `all` (`23` scenarios)

| Config | N | Schema Valid | 1st / Retry / Fallback | Fmt Viol | Rule Viol | Any Viol | Exact vs Rules | LLM-Only Exact | Avg s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules` | 23 | n/a | — | 0 | 0 | 0 | 23/23 | n/a | 0.0 |
| `llm_raw` | 23 | 23/23 | — | 1 | 13 | 14 | 3/23 | 3/23 | 3.1 |
| `llm_gated_fallback` | 23 | 37/37 | 9/7/7 | 0 | 0 | 0 | 12/23 | 5/16 | 3.8 |
| `ablation_no_schema` | 23 | 0/46 | 0/0/23 | 0 | 0 | 0 | 23/23 | n/a | 2.5 |
| `ablation_no_priors` | 23 | 36/36 | 10/7/6 | 0 | 0 | 0 | 11/23 | 5/17 | 3.0 |
| `ablation_no_memory` | 23 | 31/31 | 15/5/3 | 0 | 6 | 6 | 7/23 | 4/20 | 3.4 |
