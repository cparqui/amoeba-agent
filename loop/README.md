# Experiment loop

A background loop that proposes, builds, runs and records experiments. Progress is in
[`docs/logbook.md`](../docs/logbook.md). Settings are in [`goals.yaml`](goals.yaml).

```
python -m loop.driver run       # start, or resume after a pause / crash / reboot
python -m loop.driver status    # round, next step, usage, why it last stopped
python -m loop.driver pause     # finish the current step, then stop (resume with `run`)
python -m loop.driver stop      # finish the current step, then stop for good
```

To run it in the background: `nohup python -m loop.driver run > loop/driver.log 2>&1 &`

## Steps

| Step | Who | Uses subscription |
|---|---|---|
| analyze / plan: log last round, propose the next | Claude (Opus) | yes |
| implement: write and smoke-test code | Claude (Sonnet) | yes |
| run: the experiment on local models | `run_cmd` from the spec | no |
| score: metrics against thresholds | scorer in `loop/protected/` (yours) | no |

## Pausing

Pause is checked before each step, never mid-step, so no work is lost. Only the Claude
steps use your subscription; a running experiment uses the GPU, not your limits, so it is
fine to let it finish. The loop also pauses itself when the 5-hour window is above
`five_hour_ceiling` (it sleeps until the reset) and halts at the weekly limits.

## When it stops

Success (every threshold met on the tuning split, then on the held-out split), a plateau,
`max_rounds`, two failed steps in a row, a usage ceiling, a `PAUSE` or `STOP` file.
The reason is in `status` and in `state.json`.

## What the agents may not touch

`goals.yaml` and `protected/` (scorer, gold graphs). The driver hashes `protected/` and
refuses to continue if it changed. Everything is committed locally after each step; the
loop never pushes or merges.
