# Reframing the roadmap around Track B: review notes

2026-12-27, branch `claude/reframe-v2`, from `amoeba-agent` `origin/main` (e5943c1).

**Citations.** `s3:path` means `amoeba-lab`, branch `exp/b0-s3` (b57d48b). Other lab branches are named in full. Paths without a prefix are in this repository. "My check" means a diagnostic I ran for these notes: tuning split only, not part of any series and not approved by anyone (appendix).

## Read first: what the evidence does not support

1. **B0 did not show that latent prediction error is a usable surprise signal.** The scorer that passed predicts no latent. It has no JEPA encoder, no action input and no graph input. It is a small word-level model that gives each word a probability and trains itself on the stream it is scoring (`s3:lab/latent/model.py`, `run.py`).
2. **It passes only while it keeps training.** With the same weights frozen, it detects no rule change and its pooled correlation with `H_true` falls from 0.91 to 0.23 (`s3:workflows/experiment/series/b0-s3/rounds/03/latent_frozen.jsonl`, scored in my check). The target design requires a frozen world model, so that memory has to grow in the graph.
3. **No Track A experiment can move to a Track B model today.** Of 41, none moves, 11 stay and 30 cannot be decided until a gate is run.
4. **The evidence does not argue for making Track B the main line.** I have made the change because you asked for it. It is a bet on B3, which has not run. (The owner confirmed the bet on 2026-12-30, with a stop rule on B3: see Owner decisions below.)

What is supported: the B0 recipe, adapting online, met every approved threshold on the tuning split and on the held-out split, at under 10% of the LM scorer's time per step (`s3:workflows/experiment/series/b0-s3/rounds/03/metrics.json`, `metrics_holdout.json`).

**One change to check.** The B0 "Fails" action was "Park Track B until Phase 6", which contradicts Track B being the main line. I replaced it with an owner review of whether Track B stays the main line, and added the same for a B3 + B4 failure. Restore the old action if you want an automatic stop. One assertion in `tests/test_import_roadmap.py` quoted the old action and now quotes the new one.

## Where Track B stands

| Experiment | State | Record |
|---|---|---|
| B0 | Three series. The third, `b0-s3`, passed | `s3:docs/logbook/b0.md`, `b0-s2.md`, `b0-s3.md` |
| B2 | Built; no scored round. The round 01 log ends on an unrecognized `--model` argument; a later commit on the branch changes this. Only a smoke test is recorded (dev precision 0.92, recall 0.44) | branch `exp/b2`: `docs/logbook/b2.md`, `workflows/experiment/series/b2/rounds/01/run.log` |
| B3 | Charter ready for review, marked do not run: the graph-conditioned frozen world model (pl-j617) is not built | branch `charter/b3`: `workflows/experiment/series/b3/CHARTER.md`, `goals.yaml` |
| B1, B4–B7 | No series branch in the lab clone | |

## What the passing scorer computes

In my words, from `s3:lab/latent/` and the passing round's `spec.json` and `summary.json` (`s3:workflows/experiment/series/b0-s3/rounds/03/`).

- **Words.** An observation is split on whitespace. Words are cut at 24 characters and an observation holds at most 96.
- **Word vectors.** Each word becomes 32 numbers from a character autoencoder that is trained first and then frozen. The vector encodes spelling, not meaning.
- **Context.** A 3-layer, width-192 causal transformer reads the previous observation's words, then the current ones. It sees nothing older, no action and no graph.
- **Price of a word.** The score is the negative log of a mixture of four sources: copy a word from the context; take the number that followed the same label last time and add a predicted step (−32 to 32); pick a word seen earlier in this stream; or, for a new word only, spell it with a frozen character n-gram (up to 4 previous characters). The end of the observation has its own probability.
- **S** is the sum over words, in nats. The model has no mean or variance in this configuration, so no Gaussian or latent prediction remains.
- **Online learning.** Each stream starts from a copy of the pretrained weights. Every second step an Adam update is made on replay from that stream.
- **Pretraining** uses line-world, null-replay, calibration and invented template streams, and no petri text (`data.py`). The calibration streams include random symbols from the same generator family as the test's random streams.
- **Size.** 1.4M parameters in the world model, 577k in the word encoder, 459k spelling counts (`summary.json`; a 1.5M decoder is also counted there).

## What the results show, and what they do not

### Measured by the series

| `b0-s3` round 3 | Tuning | Held-out | Bar |
|---|---|---|---|
| Spearman(S, `H_true`), this scorer | 0.913 | 0.913 | |
| Spearman(S, `H_true`), LM scorer | 0.376 | 0.379 | |
| Margin | +0.537 | +0.534 | ≥ 0 |
| Within petri only, this scorer (no threshold) | 0.556 | 0.566 | |
| Within petri only, LM | 0.581 | 0.569 | |
| Cost ratio | 0.085 | 0.082 | ≤ 0.10 |
| Noise floor, detection, false alarm | pass | pass | |

Sources: `metrics.json` and `metrics_holdout.json` in round 03; LM within petri from branch `charter/b0`, `workflows/experiment/series/b0/CHARTER.md`.

- The LM scorer in this comparison (`lfm2.5-2.6b`) is given only the previous observation as context (`s3:workflows/experiment/series/b0-s3/protected/lm_baseline.py`). No LM with a longer history has been measured.
- The pooled margin comes from telling stream kinds apart. Within petri the scorer ranks `H_true` about as well as the LM, or slightly worse.
- Held-out means new seeds from the same generators, not new kinds of stream.
- Detection compares each changed stream with its unchanged twin, step for step (`protected/score.py`). A live cell has no twin.
- The detection test was replaced twice and the 200-step warm-up was chosen on the tuning streams (`score.py`, `goals.yaml`, `s3:docs/logbook/b0-s3.md`). The held-out pass is the only check on new seeds.
- The logbook's own limit on detection: it partly means "this number is new to the stream", not "the rule changed" (branch `exp/b0-s2`, `docs/logbook/b0-s2.md`).
- The spelling rule of round 3 was not what turned the verdicts: round 0 would also pass detection and false alarm under the new scoring rules (`s3:docs/logbook/b0-s3.md`, from a script, not the official scorer).
- Series 1's first recipe was closest to "latent code length" (a Gaussian over the word vectors). It had a margin of +0.123 and failed noise floor, false alarm and detection (`s3:docs/logbook/b0.md`, round 1). A JEPA encoder was considered there and not built.

### My checks (tuning split)

**Frozen weights.** `latent_frozen.jsonl` is the same pretrained model with no updates. The series wrote it as an unscored diagnostic. Its design notes expected trouble: "petri is not among the chartered pretraining streams, so a frozen model cannot know the petri rule" (`s3:docs/logbook/b0.md`).

| Output scored with the series' `score.py` | Margin | Pooled | Within petri | Detection |
|---|---|---|---|---|
| Round 03, adapting (committed) | +0.537 | 0.913 | 0.556 | pass |
| Round 03, frozen (committed) | −0.151 | 0.226 | 0.456 | fail |
| Ablation `revert-r02`, adapting, seeds 0/1/2 | +0.536 each | 0.912–0.913 | 0.549–0.553 | pass |
| Same, frozen | −0.126 / +0.009 / −0.335 | 0.250 / 0.385 / 0.041 | 0.637–0.640 | fail |

Noise floor, false alarm and cost pass in every row. `revert-r02` is the final recipe again with three seeds; its per-step files are untracked, under `/media/nfs/projects/parhelion/amoeba-lab/workflows/experiment/series/b0-s3/ablation/`.

This does not show that no frozen model can pass. The recipe was designed to adapt, and its context is one observation, so it has nowhere but its weights to keep a rule.

**Distance from `H_true`** (mean S − `H_true` in bits per observation, steps ≥ 200; round 03 and three ablation seeds):

| Scorer | Petri (mean `H_true` 1.47) | Random (32.0) | Deterministic (0) |
|---|---|---|---|
| LM, previous observation only | 49.7 | 12.6 | 14.5 |
| B0, adapting | 3.2–3.6 | 0.6–1.1 | 0.0 |
| B0, frozen | 44–56 | 0.2 | 0.0 |

Adapting, it is far closer to `H_true` than this LM. The petri gap closing only when weights update means the weights are learning the petri regularities, which is the job the design gives to the graph. The conversion from nats assumes the costs are log-probabilities of a normalized distribution; the copy kernel is not normalized, so I have not verified that.

**Alarm without the twin.** The 20-step alarm in `score.py` fired after the change in 0 of 9 cases (three changed streams × three ablation seeds, adapting). A cell watching only its own S would not have noticed.

**A counting control.** I wrote an adaptive word-count model with no network and no pretraining, declared it before running it, and ran each variant once. With bigram counts its pooled correlation is 0.743, so it also beats the LM's 0.376. It fails noise floor, detection and false alarm. So the margin threshold alone is a low bar, and the other gates do separate B0 from counting.

### Estimated or hoped, not measured

- The latent cell being 30–100× cheaper per step (`docs/latent-pmda.md`, "Rough estimates ... not measured").
- A world model that gives Decide a calibrated distribution.
- A frozen model, conditioned on a graph, giving positive ΔS (B3).
- Memory growing in the graph around frozen weights (B4, the central claim).
- A JEPA encoder, a learned writer, latent Decide and latent consensus.

## Track A experiments, one by one

**Moves** means a Track B component that has passed can take the role now. **Cannot decide yet** means a Track B component is designed for the role and has not passed or run. **Stays** means no Track B component covers what is measured, or moving it would defeat its purpose.

Count: moves 0, stays 11, cannot decide yet 30.

| ID | Experiment | Decision | Reason |
|---|---|---|---|
| A0.0.1 | KG construction, given ontology | Cannot decide (B2) | B2's decoder is built for this task and has no scored round |
| A0.0.2 | KG construction, open vocabulary | Stays | B2's decoder picks relations from a given list, so it cannot invent them (branch `exp/b2`) |
| A0.1 | Loop latency per stage | Stays | Baseline that Track B's cost claims are compared with; measure again after a swap |
| A0.2 | Throughput and routing | Stays | Routes language models; no Track B stage to route |
| A0.3 | Scoring vs generation cost | Stays | LM arm unchanged. A B0 arm (S only) waits for a port and your call on B0 |
| A0.4 | Prompt ordering and cache reuse | Stays | About LM prompt caching and the cost of ΔS; B0 has no ΔS |
| A0.5 | Scorer noise and calibration | Stays | LM arm unchanged; B0 arm waits as for A0.3. B0's repeat-scoring noise has not been measured, and GPU training is not bit-reproducible (`s3:docs/logbook/b0-s3.md`) |
| A0.6 | World-model growth | Stays | Measures the current writer; no Track B writer exists |
| A0.7 | Memory per cell | Stays | Measure again if per-cell online weights are added |
| A1.1 | Surprise curve, one hidden rule | Cannot decide (B3, B4) | An adapting scorer would learn the rule itself |
| A1.2 | Excess bits toward zero | Cannot decide (B3, B4) | As A1.1; a latent model also needs a way to report bits |
| A1.3 | ΔS on rule-governed steps | Cannot decide (B3) | This is B3's question; its model is not built |
| A1.4 | PMDA versus alternatives | Cannot decide (B3, B4) | Follows the default cell |
| A1.5 | Size penalty sweep | Cannot decide (B3, B4) | Stated in held-out excess bits |
| A1.6 | Forgetting under rule change | Cannot decide (B3, B4) | Follows the default cell |
| A1.7 | Relevance-weighted surprise | Cannot decide (B3, B4) | A pooled latent likelihood has no tokens to weight, so it may have to stay on the LM scorer |
| A1.8 | Ontology divergence | Cannot decide (B3, B4) | Compares excess bits across cells |
| A1.9 | Ontology construction | Cannot decide (B3, B4) | The hybrid keeps the SLM as proposer until B5 |
| A2.1 | Behavior suite | Cannot decide (B6) | Needs action-conditioned Decide; B0 takes no action |
| A2.2 | Dark room and curiosity | Cannot decide (B6) | As A2.1 |
| A2.3 | Sleep consolidation | Cannot decide (B3, B4) | Follows the default cell |
| A2.4 | Text games vs AriGraph | Stays | No Track B experiment pretrains for this environment |
| A2.5 | ARC-AGI-3 | Stays | No Track B experiment covers it |
| A2.6 | Verified vs unverified consolidation | Stays | Defined as LoRA on a frozen language-model base |
| A3.1 | Inheritance schemes | Cannot decide (B3, B4) | Follows the default cell |
| A3.2 | Mutation operators | Cannot decide (B3, B4, B5) | Prompt-rewrite operators apply only while stages are prompted |
| A3.3 | Quality-diversity vs fitness | Cannot decide (B3, B4) | Follows the default cell |
| A3.4 | Horizontal transfer | Cannot decide (B3, B4) | Follows the default cell |
| A4.1 | Division of labor | Cannot decide (B3, B4) | Follows the default cell |
| A4.2 | Lateral inhibition | Cannot decide (B3, B4) | Follows the default cell |
| A4.3 | Consensus as shared interface | Cannot decide (B7) | Latent cross-verification is B7 |
| A4.4 | Vocabulary construction | Cannot decide (B7) | As A4.3 |
| A5.1 | Development from one cell | Cannot decide (B3, B4) | Follows the default cell |
| A5.2 | Regeneration | Cannot decide (B3, B4) | Follows the default cell |
| A5.3 | Cheater resistance | Cannot decide (B3, B4) | Follows the default cell |
| A5.4 | Germ-line emergence | Cannot decide (B3, B4) | Follows the default cell |
| A6.1 | Graph-to-weights consolidation | Cannot decide (B3, B4) | Gated on A2.6; the design also places adapters on `F_φ` |
| A6.2 | Adapters from surprising transitions | Cannot decide (B3, B4) | As A6.1 |
| A6.3 | Per-type adapters | Cannot decide (B3, B4) | Which base model is adapted follows the default cell |
| A6.4 | Multimodal sensory cells | Cannot decide (B1) | B1 has no series |
| A6.5 | Trained encoders and decoders | Cannot decide (B2, B5) | Already the Track B question |

## What changed in the documents

- `roadmap.md`: "Two tracks" is now "Main line: Track B", with the rule for moving an experiment and a proposed order of work; each phase states its models; the A0.3 and A0.5 exit lines name which scorer the bar applies to.
- `custom-models-track.md`: status table; B0 pass criteria now match what was approved for the series (`s3:workflows/experiment/series/b0-s3/goals.yaml`, `protected/score.py`); gates have failure actions; the hybrid cell is limited to environments its world model was pretrained for; three risks added.
- Decide: the documents said both that the hybrid cell drives Decide with Track B's world model and that B6 gates latent Decide. Decide now waits for B6 everywhere.
- `latent-pmda.md`, `architecture.md`, `README.md`: statuses brought up to date. `architecture.md` now says today's scoring prompt has no history or action (`src/amoeba/agent.py`, `_score_context`). `README.md` said surprise scoring was not implemented; it is (`LlamaScorer`).
- Paper claims corrected from the paper pages (below).

"Proposed, not approved" in the gates section: the hybrid cell should not drop the LM scorer until its frozen world model meets the B0 thresholds and can report excess bits.

## Open questions for you

1. Does `b0-s3` count as B0's gate pass, given that it does not compute latent prediction error?
2. Which model does Track B develop: the latent world model as designed, or the word code-length model that passed? The gates assume the first.
3. Do you approve the proposed condition on the hybrid cell?
4. May B3's pretraining include the relation format and petri-like text? Its charter requires the world's text. What it may contain decides how much a pass means.
5. How will a latent world model report excess bits?
6. Should Phase 1 learning runs wait for B3 and B4? I left them unblocked.
7. B2's series sets its bar at the baseline minus 0.10, which is far below A0.0.1's 0.8. Is a B2 pass then enough to move Perceive?
8. Should the LM baseline get the same history as the cell would, before "cheaper and as good" is claimed?
9. The `b0-s3` charter header still says it is a proposal not to be run, although it ran (`s3:workflows/experiment/series/b0-s3/CHARTER.md`).

## Owner decisions (2026-12-30)

Answers to the questions above, and what changed after them.

1. **B0** does not count as the latent gate. Its thresholds become part of B3's pass criteria, met by a frozen world model.
2. **Which model:** the latent world model as designed. The cell is audio-visual from the start: video and audio, with a text stream only at level L5.
3. **The hybrid cell** is no longer the next step. B3, B4 and B6 run on AV Petri with a rule enumerator proposing edits; the SLM proposer stays only as the comparison arm in text worlds. The condition proposed above is kept as B3's pass criterion.
4. **B3 pretraining** may use the whole petri family with rules drawn at random per episode, never the held-out rule instances. The graph must carry the instance's rule.
5. **Excess bits:** `H_true` is known in AV Petri, so B3 reports how S ranks and tracks it. Absolute excess bits wait for a decoder.
6. **Phase 1 runs on Track A** do not resume. Track A is frozen as a reference, except A1.3.1, which runs now as the oracle for B3.
7. **B2** moves to level L5 with the text stream.
8. **The LM baseline's context:** as it stands for A1.3.1, which now sees the previous observation and action (PR #28).
9. **The `b0-s3` charter header** should be corrected in `amoeba-lab`.

**What changed.** The program now runs on a ladder of environments ([environments.md](environments.md)): AV Petri (L0), AV Gridworlds and Craftax (L1), ARC-AGI-3 (L2), audio-visual physics (L3), SoundSpaces houses (L4) and language (L5), with colony levels C0–C3. The first agent to graduate L0 (B11) is the baseline, and every later change must beat the baseline of its level before it moves up.

## Corrections (2026-12-31)

- B2's first series did run: 10 rounds, none passing all three bars (`exp/b2`). The table above says no round was scored.
- `scripts/roadmap_deps.yaml` has since changed.
- A1.3.1's first series finished without meeting its bar. A second series is on hold unless B3 fails.

## Paper claims

Read on the abstract or project page only, not the full text: arXiv:2511.08544, 2605.26379, 2610.39302, 2611.31216, 2611.16182, 2611.12137 and le-wm.github.io.

- Corrected: LeJEPA's single hyperparameter is for the combined objective; Das & Chaudhari's conflict is with the alignment term; Klindt et al. derive the Gaussian condition rather than assume it; LeWorldModel plans in about 1 second, not under one.
- arXiv:2611.12137 challenges the uniqueness premise of a Gaussian extension; its page does not name the paper it answers.

## Not verified

- Cited in the documents and not read, so left as they were: V-JEPA 2-AC, Dreamer, TD-MPC2, MuZero, active inference, Plan2Explore, compression progress, REALM, RETRO, AriGraph and Buehler 2026.
- I did not open any held-out data or re-run the held-out check; those numbers are the series' own.
- I re-scored saved outputs. I did not retrain or re-run the model.
- Whether pl-j617 has progress outside the two repositories.
- The roadmap importer does not overwrite existing epics (`scripts/import_roadmap.py`), so beads epics keep the old text until edited. `scripts/roadmap_deps.yaml` is unchanged.
- Existing fault, not fixed: the importer cuts B4's pass criterion at the `\|` in `\|G\|`.

## Appendix: reproducing my checks

Set `LAB` to an `amoeba-lab` clone and work in an empty directory. This takes the committed round 03 outputs; for the ablation seeds, copy `latent.jsonl` or `latent_frozen.jsonl` from the untracked directories named above.

```bash
R=origin/exp/b0-s3:workflows/experiment/series/b0-s3
mkdir -p bin data/tune adapting frozen
git -C "$LAB" show $R/protected/score.py > bin/score.py
git -C "$LAB" show $R/protected/data/lm_tune.jsonl > data/lm_tune.jsonl
for k in petri random deterministic change; do for s in 0 1 2; do
  git -C "$LAB" show $R/protected/data/tune/${k}_s$s.jsonl > data/tune/${k}_s$s.jsonl
done; done
git -C "$LAB" show $R/rounds/03/latent.jsonl > adapting/latent.jsonl
git -C "$LAB" show $R/rounds/03/latent_frozen.jsonl > frozen/latent.jsonl
for d in adapting frozen; do python3 -I bin/score.py --split tune --data "$PWD/data" $d; done
```

Excess bits: for each non-change stream and each step ≥ 200, subtract the stream's `h_true` from `s` (divide B0's `s` by ln 2 first; the LM file is already in bits) and average by stream kind.

Alarm without the twin: for each `change_sN`, `score.window_alarms(s, score.alarm_limit(s), 1000, 2000)`.

Counting control (`ms` omitted here; it affects only the cost metric):

```python
import json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

def spell(w):
    return (1 / 96) ** (len(w) + 1)

def run(order, data, out):  # order 2 is the bigram variant; h_true is never read
    with open(out, "w") as f:
        for path in sorted(Path(data).glob("*.jsonl")):
            uni, bi = Counter(), defaultdict(Counter)
            for step, line in enumerate(open(path)):
                words = json.loads(line)["text"].split() + ["<end>"]
                n, t = sum(uni.values()), len(uni)
                s, prev = 0.0, "<start>"
                for w in words:
                    p = (uni[w] + t * spell(w)) / (n + t) if n else spell(w)
                    if order == 2 and prev in bi:
                        h = bi[prev]
                        p = (h[w] + len(h) * p) / (sum(h.values()) + len(h))
                    s -= math.log(p)
                    prev = w
                prev = "<start>"
                for w in words:
                    uni[w] += 1
                    bi[prev][w] += 1
                    prev = w
                f.write(json.dumps({"stream": path.stem, "step": step, "s": s, "ms": 0.001}) + "\n")

run(int(sys.argv[1]), sys.argv[2], sys.argv[3])
```
