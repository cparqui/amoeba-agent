# Benchmark results (JSON)

`python -m amoeba_environments.bench` runs N concurrent cells (one OS process each) on a calibration
stream and writes one results document. `schema_version` is bumped on any breaking change (current: **1**).
A0.1, A0.2 and A0.7 read this format.

## Top level

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | int | Results schema version. |
| `started_at` | float | Unix time the run started. |
| `wall_s` | float | Wall-clock seconds from spawning the cells to the last one finishing. |
| `config` | object | `cells`, `stream`, `steps_per_cell`, `seed` (cell *i* uses `seed + i`), `base_url`, `scorer_url`, `genome` (null = default/packaged). |
| `host` | object | `platform`, `python`, `cpu_count`. |
| `cells` | list | One record per cell (below), ordered by `cell_id`. |
| `summary` | object | Run-level aggregates (below). |

## `cells[]`

| Field | Type | Meaning |
|---|---|---|
| `cell_id` | str | `bench-<i>`. |
| `pid` | int | Process id of the cell. |
| `steps` | int | Steps completed. A JSONL stream stops the cell when exhausted. |
| `step_errors` | int | Steps that raised (model server down, etc.). A cell gives up after 5. |
| `action_fallbacks` | int | Steps where Act's output was invalid and a fallback was used. |
| `wall_s`, `steps_per_s` | float | Time spent stepping and throughput of this cell. |
| `rss_bytes` | object | `start` (before the first step), `end`, `peak` (kernel high-water mark, VmHWM), `max_sampled` (largest value sampled after a step). Per-cell resident memory. |
| `disk_bytes` | int | SQLite size on disk at the end, including `-wal`/`-shm`. |
| `entities`, `relations` | int | World-model size at the end. |
| `latency_ms` | object | Per stage (`perceive`, `retrieve`, `score`, `model`, `update`, `decide`, `act`, `total`): `count`, `mean`, `p50`, `p90`, `p99`, `max` in milliseconds. Percentiles are linearly interpolated. `score` is near zero when no `--scorer-url` is given. |
| `surprise` | object | `scored_steps`, `mean_bits_with_model`, `mean_excess_bits` (null when nothing was scored or the stream has no `H_true`). |
| `stderr` | str or null | Tail of the cell's stderr (first error message, etc.). |

## `summary`

| Field | Meaning |
|---|---|
| `total_steps`, `steps_per_s` | Steps across all cells and aggregate throughput over `wall_s`. |
| `rss_bytes_sum_peak`, `rss_bytes_max_peak` | Sum and max of the cells' peak RSS. |
| `disk_bytes_sum`, `disk_bytes_max` | Sum and max of the cells' SQLite bytes. |
| `step_errors` | Total failed steps. Treat a non-zero value as a failed run. |
| `latency_ms` | Per stage: `count`, `mean` (step-weighted over all cells), `p50_worst_cell`, `p90_worst_cell`, `p99_worst_cell` (the largest per-cell percentile), `max`. |

Cells share the machine and the model server, so latency at N cells includes contention; compare
runs at N = 1, 2, 4 for the scaling curve. Cells start together but are not barrier-synchronised.
