# Experiment logbook

One entry per round of the research loop, newest at the bottom. Each entry says what was asked,
what was run, the numbers (computed from the run directories, not from memory), what the outputs
look like, what went wrong with the experiment itself, and what the data does and does not show.
Run data lives in `runs/` (not in git); paths below are relative to the repo root.

## Round 0: E0.0 internal-language translation

Status: **finished, superseded** (the question is answered well enough to move on; the metrics are
not good enough to build on). Run 2026-11-27, re-judged 2026-12-03, written up 2026-12-11.

**Question.** Can a small local model, with no fine-tuning, turn an observation (event line, English
sentence or JSON) directly into relations in a custom syntax, reliably and consistently enough to
build a knowledge graph from?

**What was run.** `runs/e0.0/20261127-172901` (re-judged in `…-172901-rejudged`).
- 4 translating models: lfm2.5-350m, qwen3.5-0.8b, gemma3-1b, inkling2-mini. lfm2.5-2.6b was the judge only.
- 3 syntaxes (s-expressions, Prolog, JSON) x 3 lexicons (empty, seeded, evolving) x 2 decodings
  (free; constrained = a grammar forces parseable output) x 3 repeats, temperature 0.7.
- 32 observations (6 paraphrase groups of 3-4, 3 with an unidentifiable thing), 33 questions in total.
  6,912 translations. The judge answered the questions for repeat 0 only (2,376 answers + 33 on raw input).
- Pilots on gemma3-1b afterwards, all constrained except free-form: `promptlab-1` (register-slot
  syntax, 3 repeats), `promptlab-2` (schema prompts, 3 repeats), `freeform-gemma` (no syntax, temp 0),
  `twopass-1` (free triples, then the model converts them to s-expressions, temp 0).

### Results

Fidelity = share of questions the judge answers correctly from the translation alone (raw input
scores **0.94**). "strict" removes a grading bug (see Problems). Consistency = overlap (0-1) of the
facts produced for paraphrases of the same thing. Stability = overlap across repeats of one observation.

| Main run, by model | fidelity | strict | parse rate | consistency | stability | latency p50 | tokens |
|---|---|---|---|---|---|---|---|
| lfm2.5-350m   | 0.30 | 0.21 | 0.68 | 0.02 | 0.24 | 0.02 s | 14 |
| qwen3.5-0.8b  | 0.45 | 0.43 | 0.87 | 0.02 | 0.06 | 0.08 s | 48 |
| gemma3-1b     | 0.56 | 0.53 | 0.88 | 0.07 | 0.53 | 0.06 s | 16 |
| inkling2-mini | 0.56 | 0.52 | 0.91 | 0.12 | 0.24 | 6.44 s | 368 |

| Main run, by syntax / decoding | fidelity | strict | parse rate | consistency | stability |
|---|---|---|---|---|---|
| s-expr free / constrained | 0.47 / 0.48 | 0.42 / 0.43 | 0.75 / 0.99 | 0.05 / 0.03 | 0.28 / 0.27 |
| Prolog free / constrained | 0.39 / 0.45 | 0.35 / 0.41 | 0.60 / 0.99 | 0.08 / 0.04 | 0.22 / 0.28 |
| JSON free / constrained   | 0.46 / 0.54 | 0.41 / 0.51 | 0.68 / 1.00 | 0.07 / 0.07 | 0.22 / 0.34 |

Lexicon mode made no difference (fidelity 0.46-0.47, consistency 0.05-0.08 for all three).
Best single condition: gemma3-1b / s-expr / evolving / constrained, fidelity 0.73, consistency 0.01.
Highest consistency of any of the 72 conditions: 0.32. Target was parse >= 0.95, consistency >= 0.8,
fidelity within 0.10 of raw: no condition met it.

| Pilots (gemma3-1b) | fidelity | strict | parse rate | consistency |
|---|---|---|---|---|
| E0.0 prompt, constrained (promptlab baseline) | 0.63 | 0.60 | 1.00 | 0.01 |
| register-slot syntax (promptlab-1, 2 variants) | 0.17-0.18 | 0.06-0.07 | 0.00-0.33 | ~0 |
| schema / schema+example / closed relation list (promptlab-2) | 0.24 / 0.51 / 0.30 | 0.20 / 0.44 / 0.26 | 0.97-1.00 | 0.03-0.08 |
| one pass, E0.0 prompt, temp 0 (twopass-1) | 0.64 | 0.61 | 1.00 | 0.00 |
| two pass: triples, then model converts (twopass-1) | 0.36 | 0.33 | 1.00 | 0.00 |
| free-form "plain" / "graph" / "triples" (freeform-gemma) | 0.82 / 0.82 / 0.79 | 0.82 / 0.82 / 0.76 | n/a | n/a |

### What the outputs look like (repeat 0, s-expr, evolving lexicon)

1. *"The red cup is on the table."* inkling2-mini, free: `(on cup table)` `(has_property cup red)`.
   **Good**: both facts, clean shape. gemma3-1b gives `(on cup table)` and drops "red".
2. Same sentence, lfm2.5-350m: `(on red cup table)`; qwen3.5-0.8b: `(on (red cup table))`.
   **Bad**: parses, but "red" became an argument; the judge still answers "table", so fidelity counts it right.
3. *"The door is not open."* gemma3-1b: `(not open door)`. **Bad structure, full marks**: `not` should
   wrap a statement `(not (open door))` (as qwen3.5-0.8b wrote). The judge reads the words and answers "no".
4. *"Probably, though not certainly, cell_c is a predator."* inkling2-mini, free: `(probably (predator cell_c))`.
   **Good**: uncertainty wraps the fact. gemma3-1b: `(probably cell_c predator)`, a 3-place relation instead.
5. Same sentence, inkling2-mini, constrained: `(s 1) (not (lit lamp)) (at_time_3_1_1_1_1_1_1_1… (predator ?x1)))…`.
   **Bad**: under the grammar, inkling often replays the prompt's examples (lamp, kettle) and loops; 12% of
   its constrained outputs mention the kettle/lamp examples, 80 hit the 1,024-token cap.
6. Two-pass, same sentence: free triple `Cell_c | is a predator | Probably` became
   `(relation is a) (relation predator) (subject cell) (object is)…`. **Bad**: the conversion step
   took the format words literally and lost the meaning that the free-form step had.

### Problems found in the experiment itself

- **Judge token limit.** The judge (lfm2.5-2.6b) reasons before answering; `max_tokens=40` cut every answer
  off first. All 2,409 answers in the original `judge.jsonl` are blank, so every fidelity is 0.00.
  The re-judge fixed the data, but `experiments/translation/run.py:363` still hard-codes 40.
- **Substring grading bug.** An answer counts as correct if an accepted answer appears anywhere in it,
  so "no" matches inside "unknown". 103 of 2,376 judged answers are "unknown" credited as "no" on the
  door and predator questions (o06, o13, o22, o23). The "strict" columns remove these.
- **"unknown" is also a right answer.** For the two "what is it?" questions about unidentified things
  (o15, o24) the accepted answer is "unknown", which is also the judge's default when the
  information is missing. 77 credits come from a bare "unknown", so an empty translation can score.
- **Fidelity rewards copying, not graphs.** It checks that answer words survive. Free-form "graph"
  outputs average 1,922 characters for 43-character inputs and include the input verbatim 8 of 32
  times; they score highest. Examples 2 and 3 show broken relations getting full marks.
- **Example leakage.** The kettle/stove/lamp examples in the prompt show up in 494 of 6,912 outputs
  (inkling2-mini 14%, lfm2.5-350m 7.5%, qwen3.5-0.8b 6%, gemma3-1b 1%), mostly under constrained decoding.
- **Small question set.** 33 questions, one per observation (two for o03), judged on one repeat. Each
  condition's fidelity rests on 33 right/wrong grades, so a gap of under about 0.2 between two single
  conditions (e.g. the 0.73 "best") can be chance. Pooled rows (hundreds of answers) are firmer.
- **Consistency is too strict to read.** It needs exactly matching facts; paraphrases that are both
  correct but phrased differently (`(has_property cup red)` vs `(color cup red)`) score 0, and two
  failed parses also score 0. It cannot tell "wrong" from "different words".

### Conclusions the data supports

- Constrained decoding fixes parsing (0.60-0.75 -> 0.99-1.00) but not meaning: fidelity moves by
  0.01-0.10 and consistency does not improve. Confirmed.
- Forcing the custom syntax costs fidelity: gemma3-1b gets 0.63-0.64 with s-expressions at temp 0
  versus 0.79-0.82 free-form. Confirmed (with the caveat that fidelity favours long, copied text).
- Letting the model convert its own free triples to s-expressions is worse (0.36). Confirmed.
- Paraphrase consistency stayed at or below 0.32 in every condition (mean 0.06). Confirmed.
- The prompt's examples leak into outputs. Confirmed, and worst for the largest model (inkling2-mini).
- More schema text in the prompt (schema, closed list, register slots) made gemma3-1b worse, not better.
- Among these models, gemma3-1b is the best trade-off (about as faithful as inkling2-mini, 100x faster,
  most stable). The lexicon mode did not matter.

**Not yet shown:**
- Whether any output is a *correct* graph: no gold-standard graphs exist, so precision (are the stated
  relations true?) and recall (are all relations captured?) were never measured.
- Whether free-form output actually contains better relations, or only keeps more of the original words.
- Whether paraphrases produce the same graph once wording differences are allowed for.
- Anything about merging the same entity seen under different names, or about graph size.
- Whether these results hold for a different judge, more questions, or more observations.

### Where this leaves the project

The next experiment must measure, against reference graphs:
- **precision** and **recall** of relations, not word survival;
- **paraphrase consistency** that tolerates synonymous relation names;
- **entity merging**: the same thing named differently is joined by an identity link, not duplicated;
- **compactness**: a graph no bigger than the facts require (no copied sentences, no example junk).

Needed first: gold-standard graphs for the observations, and a scorer whose judgements a human has
checked and approved. The judge's token limit and the substring grading bug must be fixed before reuse.

<sub>loop: analysis of E0.0 by opus at 2026-12-11T11:08:06-07:00; usage after: 5h 13%, week 9%</sub>
