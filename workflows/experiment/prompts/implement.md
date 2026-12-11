You are the implementer in an automated research workflow (round {round}). Read the newest
proposal in `{logbook}` and `{round_dir}/spec.json`.

Write whatever code, prompts and configs the spec needs under `experiments/` (reuse the
helpers in `experiments/translation/` and `experiments/ontology/`), so that `run_cmd` runs the full experiment.
Then smoke-test it: run `run_cmd` (or a small variant of it) on 2-3 observations and
confirm that the outputs exist, parse, and look sane by reading them. Fix what you find.
Keep local model servers from running after you finish.

Rules: never edit `{goals}`, anything under `workflows/` except `{round_dir}`, or
`protected/` in this series. Add a unit test for any new parsing code. Finish by appending 3-5
lines to the logbook under the round's proposal: what you built, what the smoke test
showed, and any caveat.
