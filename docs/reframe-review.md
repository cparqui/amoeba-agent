# Reframe review: Track B first

Notes behind the roadmap reframe. Brief: `designs/hermes-refresh/eval-jepa-reframe-brief.md` in the
parhelion repo. Every statement below cites a file and branch I opened; measured numbers come from
those files, and anything estimated or hoped is labelled as such. Citations use the form
`repo:branch path`. `amoeba-lab` is https://github.com/cparqui/amoeba-lab (read locally from the
mirror at `/home/tai/projects/parhelion/amoeba-lab`; the GitHub remote was unreachable from this
machine, see section 7).

## 1. The premise, checked against the evidence

The goal was: *make Track B the main line of the program, and have the Track A experiments run on
the models Track B develops, wherever the evidence supports that.*

**Supported by the evidence:**

- Track B's latent surprise signal works and is cheap. B0 passed on both the tuning split and the
  held-out split: latent S ranks steps by true surprise better than the LM scorer (holdout:
  0.913 vs 0.379 pooled Spearman), meets the noise floor, detects every injected rule change within
  three red-food items and no later than the LM, raises no pre-change alarm after warmup, and runs
  at 0.082 of the LM scorer's per-step cost
  (`amoeba-lab:exp/b0-s3 docs/logbook/b0-s3.md`, final line; scorer code
  `amoeba-lab:exp/b0-s3 workflows/experiment/series/b0-s3/protected/score.py`).
- So a latent world model can be the program's primary surprise substrate, and Track A experiments
  whose question is about scoring (A0.3, A0.5) can move onto it now. That is what the B0 decision
  gate already prescribed (`amoeba-agent:main docs/custom-models-track.md`, Decision gates).

**Not supported yet, said plainly:**

- *"Track A experiments run on the models Track B develops"* is true today only for the scorer.
  The rest of the target cell — the encoder of [latent-pmda.md](latent-pmda.md), the
  graph-conditioned world model, the learned writer, latent Decide — has no passed experiment:
  B2 is in progress and has not run a round (`amoeba-lab:exp/b2 docs/logbook/b2.md`), B3 is
  chartered but not run (`amoeba-lab:charter/b3
  workflows/experiment/series/b3/CHARTER.md`, "Do not run yet"), and B1, B4–B7 have no charters.
  The other Track A experiments therefore stay on Track A for now; section 5 says which ones move
  when.
- **The model that passed is not a JEPA in the LeJEPA/SIGReg sense.** B0's model is a word
  autoencoder with copy, vocabulary and delta heads plus a character-n-gram speller
  (`amoeba-lab:exp/b0-s3 lab/latent/model.py`; the B2 logbook calls it "B0's 32-number word
  latents", `amoeba-lab:exp/b2 docs/logbook/b2.md`), trained on line-world, null-replay and
  calibration streams (`amoeba-lab:charter/b0
  workflows/experiment/series/b0/CHARTER.md`). It validates the *surprise-signal* question, not
  the LeJEPA encoder recipe specified in latent-pmda.md. I read the LeJEPA page
  (arxiv.org/abs/2511.08544) and the LeWorldModel page (le-wm.github.io): both describe
  embedding-prediction objectives with a Gaussian regularizer; nothing B0 ran used SIGReg. The
  reframe is evidence-driven (B0 passed), not JEPA-driven; "Track B" and "the JEPA target
  architecture" are not the same thing yet.
- The detection criterion B0 passed is narrower than "detects a rule change in the world": it
  compares a changed stream against a twin whose text is identical except the changed energy
  values (`amoeba-lab:exp/b0-s3 workflows/experiment/series/b0-s3/protected/score.py`,
  `check_detection`). The b0-s2 logbook says so itself: "Detection here would partly mean 'this
  number is new to the stream', not 'the rule changed'"
  (`amoeba-lab:exp/b0-s3 docs/logbook/b0-s2.md`, round 6 limits).

## 2. What the passing scorer actually computes

Source: `amoeba-lab:exp/b0-s3 workflows/experiment/series/b0-s3/protected/score.py`, with
thresholds in `workflows/experiment/series/b0-s3/goals.yaml` (same branch) and the rules' history
in the three charters (`workflows/experiment/series/b0/CHARTER.md` on `charter/b0`, and the b0-s2
and b0-s3 charters on `exp/b0-s3`).

Inputs: per-step latent surprise `s` per stream (`latent.jsonl`: seed, stream, t, s), the gold
`H_true` stream the generator exposes, LM baseline scores (`lm_<split>.jsonl`), and self-reported
timings. Each seed has four streams of 2000 steps except `deterministic` (500): `petri`, `random`,
`deterministic`, and `change` — identical to `petri` except the red-food energy values change at
step 1000, so `petri_sN` is the built-in control twin of `change_sN`. Tune seeds are 0–2, held-out
seeds 3–4.

Five gates, all must pass (on tune; holdout is re-scored with no margin for correlation):

- `spearman_margin`: Spearman of pooled S (petri+random+deterministic) against H_true, latent minus
  LM, ≥ 0. (`spearman_petri`, petri-only, is reported but not gated.)
- `noise_floor_ok`: mean S on the deterministic stream ≤ 0.1 × std of S on the random stream,
  every seed. A scorer that cannot sit still fails.
- `detection_ok`: per changed stream, at one of the first three red-food items after step 1000,
  `s − control_s > 3 × pstdev(s at red items in steps [200, 1000))`; every changed stream must
  detect, and per stream either the LM fails to detect or the latent detects at or before the LM.
- `false_alarm_ok`: no pre-change window alarm — the trailing 20-step mean must never exceed
  mean + 3σ of steps [200, 1000), and every pre-change window must lie inside [200, 1000).
- `cost_ok`: mean ms per step, latent ≤ 0.10 × LM (needs the LM's timings; self-reported).

Amendment: steps 0–199 (`WARMUP`) set neither the detection bar nor the false-alarm limits; the
scorer reports `startup_*` separately. The logbook records that 200 was owner-approved on
2026-12-25 after seeing scores on the same tune streams
(`amoeba-lab:exp/b0-s3 docs/logbook/b0-s3.md`, rounds 0 and 3; `score.py` header comment).

Series history (all on `exp/b0-s3` unless noted):

- **b0** (`docs/logbook/b0.md`): 9 rounds. The recipe converged on correlation and noise but
  `detection_ok` never passed; final round margin +0.372, `cost_ok` 0. The B2 charter later
  summarises it as "B0 ended on plateau without passing"
  (`amoeba-lab:charter/b2 workflows/experiment/series/b2/CHARTER.md` — written before b0-s3).
- **b0-s2** (`docs/logbook/b0-s2.md`): detection rule changed to the twin-stream test above
  (`docs/logbook/b0-s2.md` charter note; `charter/b0` CHARTER.md flagged the old alarm rule as
  possibly unreachable). Nine rounds fixed cost (CUDA graphs + fused ops: 4.34 ms → 0.906–1.157 ms,
  ~7.5–9.5% of the LM) and lifted petri-only Spearman to 0.598 vs the LM's 0.581 in round 5, but
  detection still failed at the end of the series.
- **b0-s3** (`docs/logbook/b0-s3.md`): warmup rule + pricing of words new to the stream via a
  character-n-gram speller (rounds 1–3; final recipe prices only words new to the stream). Ablation
  reverting the last two rounds drops `detection_ok` to 0.667, outside the noise band, so the
  recipe is kept. Final line: "Experiment b0: SUCCESS: all thresholds met on the tuning split and
  the held-out split", holdout margin 0.534, `cost_ratio` 0.0818, all five gates 1.

## 3. What the results show

Measured, from the cited files:

- On this generator's streams, the latent scorer beats the LM scorer at ranking steps by true
  surprise, on tune seeds 0–2 and held-out seeds 3–4 (holdout: 0.913 vs 0.379 pooled Spearman;
  `docs/logbook/b0-s3.md` final line).
- It does so at ≤ 0.10 of the LM's per-step cost (holdout cost_ratio 0.0818, same line), with the
  noise floor met and no pre-change false alarms after warmup (same line; `score.py`).
- It detects every injected rule change in the changed streams within three red-food items and no
  later than the LM, under the twin-stream rule with warmup (`score.py`,
  `check_detection`; `docs/logbook/b0-s3.md`).
- The recipe is ablation-tested: dropping the two last changes moves `detection_ok` out of the
  noise band (`docs/logbook/b0-s3.md`, ablation section).
- A tune pass triggers a held-out check that was actually run on an unchanged recipe before the
  series was declared passed (`docs/logbook/b0-s3.md`, round 0 note and final line).

## 4. What the results do not show

- **Not general regime change.** Detection is against the twin control; the changed value is a
  number new to the stream. The logbook's own reading: detection "would partly mean 'this number is
  new to the stream', not 'the rule changed'" (`docs/logbook/b0-s2.md`, round 6); at round 6 "S now
  mostly says 'new to the stream'" (same section). A changed amount landing on a familiar number
  would be missed unless the model learns the arithmetic (same passage).
- **The warmup is fitted on the test streams.** 200 was chosen after seeing scores on the same tune
  streams (`docs/logbook/b0-s3.md`, rounds 0 and 3: "Only the held-out check says anything about
  new streams"). The holdout check uses different seeds, but the same generator, dish and recipe
  selection.
- **The detection bar is a small-sample estimate.** 3σ from red-food items in steps [200, 1000) of
  the same streams being tested, three red-food items per stream for the test itself
  (`score.py`, `check_detection`).
- **The headline margin is pooled.** It mixes in the easy deterministic and random streams. The
  harder petri-only number is lower: 0.566 on holdout (`docs/logbook/b0-s3.md` final line); at its
  best on tune it reached 0.598 vs the LM's 0.581 (`docs/logbook/b0-s2.md`, round 5) — parity-plus,
  not a 2.4× gap. Rounds 6–7 of b0-s2 show it can fall back to ~0.50 when the recipe changes
  (same logbook, rounds 6–7).
- **One generator, one dish, few seeds.** Tune seeds 0–2, holdout 3–4, one petri world, one rule
  flip (`score.py` stream setup). Retraining noise is real: two reruns of one recipe differed by
  0.046 in margin (`docs/logbook/b0-s2.md`, round 1 note), and GPU reruns of one command differed
  by up to 150 in S on a small run (round 3 caveats). A narrow pass is not robust evidence.
- **The LM cost denominator is self-reported** (`score.py` cost section; every b0-s2 round note
  repeats "`ms` is self-reported, with two other processes holding 4 MB each on the GPU").
- **H_true is the generator's own surprise function.** Ranking against it measures alignment with
  the dish's design, not with anything external (`charter/b0` CHARTER.md defines the streams;
  `score.py` reads the gold file).
- **Nothing about the cell.** The model saw no graph, no actions, no Decide; it was pretrained on
  line-world, null-replay and calibration streams (`charter/b0` CHARTER.md). The B0 pass says the
  surprise signal is usable, not that a cell built on it learns.

## 5. Track A experiments, one by one

Verdicts: **moves** = the experiment should now run on (or report alongside) a Track B model,
because a B gate passed; **stays** = Track A-specific or no Track B counterpart; **cannot be
decided yet** = a Track B counterpart exists but its evidence is not in. Reasons cite the files.

| ID | Experiment (roadmap) | Verdict | Reason |
|---|---|---|---|
| A0.0.1 | KG construction with ontology | stays | Question is whether off-the-shelf models build a KG; ran in lab as e0.0.1 (`amoeba-lab:main docs/logbook/e0.0.1.md`, `e0.0.1-vote.md`). Track B counterpart is B2, in progress (`exp/b2 docs/logbook/b2.md`); replacement decided by B2, not now |
| A0.0.2 | KG construction, open vocabulary | stays | No Track B counterpart exists |
| A0.1 | Loop latency per stage | stays | Asks about the prompted cell's stages; series a0-1 chartered (`exp/a0-1 workflows/experiment/series/a0-1/CHARTER.md`). The latent scorer has its own cost profile (B0 holdout 0.082×, `exp/b0-s3 docs/logbook/b0-s3.md`) but that is B0's number, not A0.1's question |
| A0.2 | Throughput and routing | stays | Track A model routing; series running (`exp/a0-2-s2`) |
| A0.3 | Scoring cost vs generation cost | **moves** | B0 passed; the gate action is "Track A reports both scorers in A0.3/A0.5" (`main docs/custom-models-track.md`). Series a0-3 chartered (`exp/a0-3`) |
| A0.4 | Prompt ordering, cache reuse | stays | Specific to LM prompt scoring; the latent scorer's caching is separate Track B engineering |
| A0.5 | Scorer noise floor and calibration | **moves** | Same gate action; the latent scorer is now a scored candidate with a measured noise floor (`exp/b0-s3 .../score.py`, `charter/b0` CHARTER.md). Series a0-5 chartered (`exp/a0-5`) |
| A0.6 | World-model growth | stays | Growth of the Track A cell's graph; Track B counterpart (B4, memory around frozen weights) not chartered |
| A0.7 | Memory footprint per cell | stays | Harness-level sizing |
| A1.1 | Surprise curve, one rule | cannot be decided yet | B4 is the counterpart (memory growth around frozen weights); not started. Stays on Track A until the B3+B4 gate |
| A1.2 | Excess bits toward zero | cannot be decided yet | Same as A1.1 |
| A1.3 | Model value ΔS on low-surprise steps | cannot be decided yet | B3 is exactly this question; chartered, "Do not run yet" pending pl-j617 (`charter/b3 .../CHARTER.md`) |
| A1.4 | PMDA vs alternatives (headline) | cannot be decided yet | B6 (latent Decide) + B4 counterparts; not started |
| A1.5 | Size penalty λ sweep | stays | Harness-level edit acceptance |
| A1.6 | Forgetting under rule change | stays | Tests the harness held-out check; B4's reset clause is its Track B analogue but B4 is not started |
| A1.7 | Relevance-weighted surprise | stays | Track A cell mechanism (genome weights); no counterpart |
| A1.8 | Ontology divergence | stays | No counterpart |
| A1.9 | Ontology construction by a cell | cannot be decided yet | B2 counterpart (`main docs/custom-models-track.md` experiments table); B2 in progress |
| A2.1 | Behavior suite | cannot be decided yet | B6 counterpart; not started |
| A2.2 | Dark room and curiosity | cannot be decided yet | B6 counterpart (β > 0); not started |
| A2.3 | Sleep consolidation | stays | Track B analogue (sleep adapters) is design only (`main docs/latent-pmda.md`) |
| A2.4 | Text games vs AriGraph | stays | Needs language/world knowledge the latent cell lacks (`main docs/custom-models-track.md`, Risks: "No prior knowledge") |
| A2.5 | ARC-AGI-3 | stays | Same reason as A2.4 |
| A2.6 | Verified vs unverified consolidation | stays | LoRA on a frozen base; no B experiment covers it |
| A3.1 | Inheritance schemes | stays | Population mechanics are substrate-independent |
| A3.2 | Mutation operators | stays | Same |
| A3.3 | Quality-diversity selection | stays | Same |
| A3.4 | Horizontal transfer | stays | Same |
| A4.1 | Division of labor | stays | No counterpart |
| A4.2 | Lateral inhibition | stays | No counterpart |
| A4.3 | Consensus as shared interface | cannot be decided yet | B7 counterpart (latent cross-verification); not started, and it needs cells trained apart — the encoder question of section 1 |
| A4.4 | Vocabulary construction | cannot be decided yet | Builds on A1.9 + A4.3; B7 counterpart |
| A5.1 | Development from founder | stays | Colony-level; no counterpart |
| A5.2 | Regeneration | stays | Same |
| A5.3 | Cheater resistance | stays | Same |
| A5.4 | Germ-line emergence | stays | Same |
| A6.1 | Graph-to-weights consolidation | stays | Confirmation gated on A2.6; no B experiment |
| A6.2 | Adapters from surprising transitions | stays | Same |
| A6.3 | Per-type adapters | stays | Same |
| A6.4 | Multimodal sensory cells | cannot be decided yet | B1 counterpart; not started (needs the multisensory dish and a dataset/licensing choice, `main docs/custom-models-track.md`) |
| A6.5 | Trained encoders/decoders per stage | cannot be decided yet | B2/B5 counterparts; B2 in progress, B5 not started |

## 6. Open questions

1. **Encoder objective for the main line.** The passed model uses a word autoencoder + speller;
   latent-pmda.md specifies a LeJEPA/SIGReg encoder. Which recipe does the main-line cell train,
   and is there a B experiment that tests it? (Sections 1 and 4.)
2. **Does detection survive a real regime change?** The bar acknowledges it may not
   (`exp/b0-s3 docs/logbook/b0-s2.md`, round 6). A dish where the changed value lands on a familiar
   number is the obvious next test.
3. **Is warmup = 200 robust?** Chosen on tune streams (`exp/b0-s3 docs/logbook/b0-s3.md`); the
   holdout check used the same generator. Other dishes may need another value.
4. **Which correlation is the headline?** Pooled margin (0.534 holdout) or petri-only (0.566
   holdout, 0.598 best on tune vs LM 0.581)? The gates use pooled; the petri-only number is the
   harder claim.
5. **Harness integration.** The gate action says the latent scorer "becomes a supported `Scorer`"
   (`main docs/custom-models-track.md`); the model lives in `lab/latent/` on `exp/b0-s3`, not in
   `src/amoeba/`. Who ports it, and when?
6. **B2 is blocked on a timing.** `latency_ok` cannot pass until the baseline is timed on a free
   GPU (`exp/b2 docs/logbook/b2.md`, "Before round 1"; `charter/b2` CHARTER.md "Before running").
7. **Seed policy for narrow passes.** Rerun gap 0.046 in margin (`exp/b0-s3
   docs/logbook/b0-s2.md`, round 1); how many seeds before a pass counts?

## 7. What I could not verify

- **Three cited papers were not opened**, so their claims are left as the existing text in
  `docs/custom-models-track.md` and are not repeated here as verified: Das & Chaudhari
  (arXiv:2611.31216), and the two rebuttals (arXiv:2611.16182, arXiv:2611.12137). The Buehler
  paper (alphaxiv.org, cited in roadmap.md Related evidence) was not opened either.
- **The four papers I did open** (arxiv.org/abs/2511.08544, arxiv.org/abs/2605.26379,
  arxiv.org/abs/2610.39302, le-wm.github.io) were read at abstract/project-page level only; no
  full-text claims are made.
- **LM baseline timings** (the `cost_ratio` denominator): self-reported per the scorer and every
  b0-s2 round note; I did not open the timing files.
- **Run data**: `runs/` is not in git; all numbers here come from logbooks, charters and scorer
  code, not re-derived from runs.
- **The e0.0.1-vote round 10 holdout figures** quoted by the B2 charter (0.429/0.462/0.750) were
  taken from the charter; I did not open the underlying answers.
- **GitHub access**: the agent environment has no GitHub credentials; both repos were read from
  local mirrors (`/home/tai/projects/parhelion/amoeba-lab`, and an `origin/main` clone of
  cparqui/amoeba-agent at e5943c1, which matches the local mirror's main).
