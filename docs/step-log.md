# Step log (JSONL)

A cell writes one JSON object per PMDA step when given a step log
(`amoeba run --step-log steps.jsonl`, env `AMOEBA_STEP_LOG`, or `Agent(step_log=StepLog(path))`).
Lines are appended; `schema_version` is bumped on any breaking change (current: **1**).

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | int | Log schema version. |
| `ts` | float | Unix time the step finished. |
| `cell_id` | str | Cell identity. |
| `step` | int | 1-based step counter of the cell. |
| `observation` | object | `text`, `affordances` (names), `h_true` (bits or null). |
| `percept` | object | Perceive output: `entities` (`mention`, `entity_id`), `facts`, `salient`. |
| `ops` | list | Relation ops proposed by Model: `op` (ASSERT/REINFORCE/WEAKEN/RETRACT), `s`, `p`, `o`, `o_is_literal`. |
| `ops_applied` | int | Ops that changed the store. |
| `surprise` | object or null | `bits_with_model`, `bits_without_model`, `model_value`, `excess`, `content_tokens`. Null when no scorer is configured or scoring failed. |
| `action` | object | `name`, `args`. |
| `action_fallback` | bool | True if Act's output was invalid and a fallback was used. |
| `timings_ms` | object | Per-stage latency: `perceive`, `retrieve`, `score`, `model`, `update`, `decide`, `act`, `total`. |
| `usage` | object | Per-stage tokens `{prompt_tokens, completion_tokens}` for `perceive`, `model`, `decide`, `act`. |
| `context` | object | `relations_in_context`, `context_chars`, `entities_total`, `relations_total`, `db_bytes`. |

## Surprise semantics

All values are bits over the observation's **content tokens** only. The scoring prompt is
`World model:\n<relations>\n\nObservation:\n` + observation text; template and relation
tokens condition the LM but add no bits (masking by character offset).

- `bits_with_model`: observation scored with the relations retrieved *before* this step's update (a prediction).
- `bits_without_model`: same scaffold with an empty relation list.
- `model_value = bits_without_model - bits_with_model` (positive: the world model helped).
- `excess = bits_with_model - h_true`, only when the environment supplied `h_true` (bits per observation).
