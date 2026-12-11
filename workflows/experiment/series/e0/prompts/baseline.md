You are the analyst in an automated research workflow for the amoeba-agent project. You are
writing the FIRST entry of the experiment logbook, about experiment E0.0 (round 0). Do not
propose or implement the next experiment yet.

## Project goal
The agent reads observations (text, events, JSON) and must build a knowledge graph of
relations between entities with a small local LLM (no fine-tuning). E0.0 asked whether
small models can write observations directly in a custom relational syntax
(s-expressions / Prolog / JSON). Read `experiments/translation/README.md`, `prompts.py`,
`syntax.py`, `metrics.py`, `run.py` and `data/observations.jsonl` first.

## Data (read-only; verify claims against it, do not just trust this brief)
- `{runs_dir}/e0.0/20261127-172901/`: the full E0.0 run (5 models x 3 syntaxes x 3 lexicon
  modes x 2 decodings x 3 repeats). Its `summary.md` shows fidelity 0.00 for every row:
  that is a BUG (the judge model, lfm2.5-2.6b, is a reasoning model and a 40-token limit ended
  its answers before any text, so `judge.jsonl` has only blank answers).
- `{runs_dir}/e0.0/20261127-172901-rejudged/`: same translations re-judged with a larger
  token limit (`summary.md`, `judge.jsonl`, `examples.md`). Raw-input fidelity is about 0.94.
- Pilot experiments on gemma3-1b made afterwards, with scripts in `experiments/translation/`
  (`prompt_lab.py`, `freeform_lab.py`, `twopass_lab.py`) and outputs in `{runs_dir}/e0.0/`:
  `promptlab-1` (register-slot syntax), `promptlab-2` (schema prompts), `freeform-gemma`
  (no syntax; "list the facts as subject | relation | object"), `twopass-1`
  (free triples then model converts to s-expressions).
- Things the project owner already concluded, to CHECK rather than repeat: forcing the custom
  syntax lowered fidelity (about 0.64 for s-expressions vs 0.79-0.82 for free-form output);
  two-pass conversion by the model was worse (0.36); constrained decoding fixes parse rate
  but not meaning; consistency across paraphrases never got above about 0.3; the prompt's
  few-shot examples leak into outputs; fidelity (answer words surviving) is a poor proxy
  for graph quality because copying the input scores well.

## What to write
Append ONE entry to `{logbook}` (create the file with a short header explaining the
logbook if it does not exist). Use the owner's reading level: plain, concrete, no jargon
without a one-line explanation. Sections, in this order:

1. `## Round 0: E0.0 internal-language translation` and a line with status (finished,
   superseded) and the date.
2. **Question** and **What was run** (models, factors, counts) in a few lines.
3. **Results**: a small table of the numbers that matter (fidelity corrected, parse rate,
   consistency, stability, latency) summarised by model and by decoding/syntax, computed
   from the data with python (`python3 -I`), not copied from memory. Include the pilots.
4. **What the outputs look like**: 4-6 short quoted examples, good and bad, with the
   observation, the model, the output and why it is good or bad.
5. **Problems found in the experiment itself** (judge token limit, metric weaknesses,
   example leakage, small question set, anything else you verify).
6. **Conclusions** that the data supports, and an explicit list of things NOT yet shown.
7. **Where this leaves the project**: a short list of what the next experiment must
   measure (precision, recall, paraphrase consistency, merging duplicate entities with an
   identity link, compact graphs) and what is needed first (gold-standard graphs and a
   scorer that a human approves). Do not design the experiment.

Rules: edit only `{logbook}`. Do not touch `workflows/`, `experiments/` or the run data.
Keep the entry under about 120 lines. Finish by printing the path and a 3-line summary.
