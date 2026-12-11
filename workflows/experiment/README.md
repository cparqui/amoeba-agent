# Experiment workflow

A background workflow that proposes, builds, runs and records experiments, within a limited share of
your Claude subscription. Progress is in a logbook per series, `docs/logbook/<series>.md`.

```
python -m workflows.experiment run       # start, or resume after a pause / crash / reboot
python -m workflows.experiment status    # round, next step, usage, why it last stopped (add -v for every step and call)
python -m workflows.experiment pause     # finish the current step, then stop (resume with `run`)
python -m workflows.experiment stop      # finish the current step, then stop for good
```

Add `--series e1` to work on another series (default `e0`). Run it in the background with
`nohup python -m workflows.experiment run > workflows/experiment/series/e0/driver.log 2>&1 &`.

## Layout

```
workflows/experiment/
  driver.py            the step machine, usage budget, pause/stop (generic)
  prompts/             generic prompts: plan.md, implement.md
  series/<name>/       one line of experiments, e.g. e0 (translation into a language)
    goals.yaml         success thresholds, stop rules, budget, models   (yours)
    prompts/           optional; a file here replaces the generic prompt of the same name
                       (baseline.md, if present, is the first step: analyse past work)
    protected/         scorer and gold data                             (yours; hash-checked)
    rounds/NN/         per round: spec.json, run/score logs, metrics.json
    state.json         where the workflow is (not in git)
docs/logbook/<name>.md the human-readable record, written by the workflow
runs/                  experiment outputs (not in git), as before
```

A new series copies the layout: its own thresholds, scorer and gold data, and any prompts that
need to differ. Only the generic steps live in the driver. If a series needs different steps, that
is the time to extend the driver, not before.

## Steps

| Step | Who | Uses subscription |
|---|---|---|
| baseline: read existing results, write the first entry | Claude (Opus) | yes |
| plan: log the last round, propose the next | Claude (Opus) | yes |
| implement: write and smoke-test code | Claude (Sonnet) | yes |
| run: the experiment on local models | `run_cmd` from the spec | no |
| score: metrics against thresholds | scorer in `protected/` | no |

## Pausing

Pause is checked before each step, never mid-step, so no work is lost. Only the Claude steps use your
subscription; a running experiment uses the GPU, so it is fine to let it finish. The workflow also
pauses itself when the 5-hour window is above `five_hour_ceiling` (it sleeps until the reset) and
halts at the weekly limits.

## When it stops

Success (every threshold met on the tuning split, then on the held-out split), a plateau,
`max_rounds`, two failed steps in a row, a usage ceiling, a `PAUSE` or `STOP` file. The reason is in
`status` and in `state.json`.

## What the agents may not touch

`goals.yaml` and `protected/`. The driver hashes `protected/` and refuses to continue if it changed.
Everything is committed locally after each step; the workflow never pushes or merges.
