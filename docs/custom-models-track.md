# Track B: custom models

Track B builds and trains the custom models of the target architecture, [latent PMDA](latent-pmda.md): a shared JEPA encoder, an action-conditioned latent world model, a learned graph writer and an action renderer. It is the main line of the program: an audio-visual JEPA cell, built on AV Petri and then taken up the ladder of [environments and levels](environments.md), where each level's best agent is the baseline the next change must beat. Track A (the harness on off-the-shelf models, Phases 0–6 of the [roadmap](roadmap.md)) is frozen as a reference: an oracle for B3 (the first A1.3.1 series), the LM-scorer comparison arm, and the proposer of graph edits where the world is text.

## Where it stands (2026-12-31)

No Track B component is in this repository or used by the harness. Records are in `amoeba-lab`, on the branch named.

| Experiment | State | Record (branch: path) |
|---|---|---|
| B0 | Series `b0-s3` met all five thresholds on the tuning and held-out splits with a word-level code-length scorer that updates its weights while it scores. It is not the latent world model described here. With weights frozen (a diagnostic the series did not score; scored in [reframe-review.md](reframe-review.md), tuning split) it detects no change, and its pooled correlation falls from 0.91 to between 0.04 and 0.39 over four pretraining runs (LM: 0.38) | `exp/b0-s3`: `docs/logbook/b0-s3.md`, `workflows/experiment/series/b0-s3/rounds/03/` |
| B2 | First series ran 10 rounds; none passes all three bars under the one-to-one scorer (held-out not scored) | `exp/b2`: `docs/logbook/b2.md`, `workflows/experiment/series/b2/rounds/` |
| B3 | Charter to be redone for AV Petri; its world model is part of Build R0 | `charter/b3`: `workflows/experiment/series/b3/CHARTER.md` (text-world version) |
| B1 | Scoped, not chartered | `scoping/b1`: `docs/scoping/b1.md` |
| B4–B7 | No series branch | |

## Main line and stand-in

The two tracks answer different questions and share most of their infrastructure.

| | Track A: off-the-shelf models | Track B: custom models |
|---|---|---|
| Question | Does a surprise-gated relational world model make a cell learn, and colonies cooperate? | Can small trained models make that loop much cheaper (30–100× is an estimate) and give Decide a calibrated predictive distribution? |
| Substrate | Prompted SLMs for every stage; base-LM log-probs for surprise | JEPA encoder, latent world model, distilled writer |
| Needs training | No | Yes: pretraining, plus sleep fine-tuning |
| Strength | World knowledge and language for free | Expected: cost, calibrated surprise, multimodality. Measured so far: the B0 word scorer takes under 10% of the LM scorer's time per step |
| Shared | Relation store, genome/soma, gating, environments, `H_true`, MLflow tracking, the `Scorer` protocol | same |

Comparisons such as A1.4 (PMDA versus PDA) run on Track A are results about Track A's models; they are run again on a Track B cell when one passes its gate. A Track B component replaces a Track A one only where its gate passes.

## Where it plugs in

Every Track B component enters through an interface Track A already has, so the harness never imports PyTorch:

| Component | Interface in `agent.py` |
|---|---|
| Latent world model (surprise) | `Scorer` protocol. The B0 word scorer does not implement it yet: it scores a stream, with no graph and no action as input |
| Encoder + retrieval embeddings | Perceive stage; `sqlite-vec` column on `relation` |
| Graph writer | Model stage (same relation operations) |
| Latent Decide + action renderer | Decide and Act stages |

S-expressions are a Track B format: the trained decoders emit them for graph edits and actions, and a serialization layer turns them into typed operations for the store interface and the environment (see Structured outputs in [latent-pmda.md](latent-pmda.md)). Track A's prompted SLMs keep JSON-schema output.

Track B's experiment code is in `amoeba-lab` (`lab/latent/`, on experiment branches), where PyTorch is an ordinary dependency. A component that passes its gate moves into its own package here, with an optional `models` dependency group. The hybrid cell, the point where the tracks meet, uses the SLM Model stage as the writer's proposal prior with Track B's world model as the scorer; latent Decide joins when B6 passes.

## Background

| Paper | Claim relevant here | Caveat |
|---|---|---|
| Balestriero & LeCun, *LeJEPA* (arXiv:2511.08544, Nov 2025) | Isotropic Gaussian embeddings minimize downstream risk; SIGReg enforces it, and the combined objective has one trade-off hyperparameter and needs no heuristics | Das & Chaudhari (arXiv:2611.31216) argue SIGReg cannot achieve its goal in practice and conflicts with the alignment term |
| Klindt, LeCun & Balestriero, *When Does LeJEPA Learn a World Model?* (arXiv:2605.26379, May 2026) | Under stated conditions LeJEPA identifies the true latents up to a linear map, which enables optimal planning in latent space | Needs stationary additive-noise transitions; the paper derives that the guarantee holds only for Gaussian latents |
| Maes et al., *LeWorldModel* (le-wm.github.io, 2026) | Stable end-to-end JEPA world model from pixels: about 15M params, a single GPU, planning in about 1 second (against 47 s for the method it is compared with) | Simple control tasks |
| Balestriero & LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs* (arXiv:2610.39302, Oct 2026) | JEPAs trained apart on any number of modalities learn the same representation up to one rotation, given good views; next-token prediction is a JEPA with bad views | Alignment metrics, not general capability. Challenged in arXiv:2611.16182 and arXiv:2611.12137 |

## Experiments

B3, B4 and B6 build the audio-visual cell on AV Petri (level L0 of [environments.md](environments.md)), and B11 is its graduation from L0, which makes it the first baseline. B12–B16 are graduation tests for levels L1–L5 and B17–B20 for colony levels C0–C3: each is passed by the best agent at that level, which must beat the level's baseline on the held-out split at equal or lower compute and not regress on lower levels. B1, B2 and B5 and B7–B10 run at the level named in the roadmap's Tracks table.

| ID | Question | Setup | Pass criteria | Track A counterpart |
|---|---|---|---|---|
| **B0** | Is latent prediction error a usable surprise signal? | Tiny encoder + world model (≤ 20M) pretrained on line-world, null-replay and calibration streams (series `b0-s3` also used invented template streams) | Spearman correlation of latent S with `H_true` ≥ the LM scorer's, pooled over the non-change streams; mean S on the deterministic stream ≤ 0.1 × the std of S on the random stream; a rule change seen within 3 red foods against the unchanged twin stream, not after the LM, on every seed; no alarm before the change; ≤ 10% of the LM scorer's per-step time. Steps 0–199 are start-up and set neither detection bar nor alarm limit | A0.3, A0.5 |
| **B1** | Does an audio-visual encoder learn aligned, predictive latents on consumer hardware? | At L3: an audio-visual JEPA (AV-JEPA or MJEPA recipe, or an adopted pretrained encoder such as JEP-AV) trained or adapted on generated ThreeDWorld scenes and a subset of natural audio-visual video; a transcript stream is added at L5 | Cross-modal retrieval R@1 well above chance per pair; anomaly AUROC ≥ 0.9 for audio–video desync; it replaces the tiny L0 encoder only if the L3 baseline improves | A6.4 |
| **B2** | Can a decoder read the internal language out of latents? | Decoder from latents to s-expressions on frozen latents, scored with A0.0 data and scorers | Fidelity and consistency within 10 points of the best A0.0.1 perceiver at a fraction of its latency | A0.0.1, A1.9 |
| **B3** | Does the graph earn ΔS through the conditioning path? | AV Petri (L0). Tiny audio-visual encoder and action- and graph-conditioned predictor pretrained on petri-family rollouts with randomized rules, then frozen; tested on held-out rule instances with hand-written true and false rule relations | On held-out rule instances: ΔS > 0 on rule-governed steps, ≈ 0 elsewhere, ≤ 0 for a false rule; the frozen world model also meets the B0 thresholds, restated for AV streams below | A1.3 |
| **B4** | Does memory grow outside a fixed model? (central claim) | AV Petri (L0). All weights frozen; edits proposed by a rule enumerator and accepted by ΔJ on a replay window and a held-out check, over a long lifetime; the SLM proposer is the comparison arm where the world is text | Held-out excess surprise keeps falling as \|G\| grows; resetting G restores it | A1.1, A1.2 |
| **B5** | Can a learned writer replace the SLM, and are s-expressions the better output format? | Writer trained on B4's accepted edits (converted from JSON through the typed schemas); arms: s-expression vs JSON output at equal decoder size | Acceptance rate and final J match the SLM writer at a fraction of its latency. Format hypothesis holds if s-expressions match or beat JSON on validity and acceptance with fewer tokens per edit | A6.5 |
| **B6** | Does latent Decide behave? | Drive function in the genome, expected-free-energy action scoring | Passes chemotaxis and homeostasis from the behavior suite on AV Petri; β > 0 escapes the dark room; beats Track A's Decide at equal compute | A2.1, A2.2, A1.4 |
| **B7** | Do cells trained apart agree up to a rotation? | 3–4 cells on disjoint data or stream subsets; orthogonal Procrustes; cross-verification in latent space vs over text | Post-rotation alignment per pair; latent cross-verification matches or beats text cross-verification on A4.3's setup at lower cost | A4.3, A4.4 |
| **B8** | Do trained joint-embedding layers over a pretrained text model beat using that model directly? | Frozen pretrained small text model; a projection and an action-conditioned predictor trained with the LeJEPA objective (SIGReg) on environment streams with varied rules, evaluation seeds excluded | Proposed, to be fixed at charter: with all weights frozen, latent S ranks `H_true` within each environment at least as well as the pretrained model's own log-probabilities on the same context, detects rule changes no later, and costs no more per step | A0.5, A6.5 |
| **B9** | How fast does a cell's ability fall as input resolution is reduced? | A rendered petri dish with known state; a frozen small pretrained vision model with a small trained readout; images downsampled or cropped in steps | No pass mark: report accuracy of the recovered state (positions, food colour, energy) and time per step against resolution, and where accuracy drops sharply | A6.4 |
| **B10** | What is the smallest useful vocabulary? | The genome's cap on vocabulary size (indices for entities and relations in the cell's s-expressions), lowered in steps on AV Petri and AV Gridworlds, with everything else fixed | No pass mark: report held-out surprise, ΔS of the graph and task scores against vocabulary size, and where they drop sharply | A1.9, A4.4 |
| **B11** | Does the full audio-visual JEPA cell graduate level L0? | AV Petri (L0) suite: B3, B4 and B6 together in one cell with frozen weights; sight-only, sound-only and cross-modal rule variants | Meets the L0 exit bar in environments.md; the cell becomes the first baseline | A1.4 |
| **B12** | Does the cell graduate level L1? | AV Gridworlds (several rules, scheduled changes) and Craftax-Classic with an event-sound wrapper | Meets the L1 exit bar; beats the L0 baseline carried up, at equal compute, without regressing on L0 | A1.6, A2.3, A3.1 |
| **B13** | Does the cell graduate level L2? | ARC-AGI-3 public games; no pretraining on ARC games | Meets the L2 exit bar: action efficiency and levels completed beat the baseline | A2.5 |
| **B14** | Does the cell graduate level L3? | IntPhys 2 scored by surprise; ThreeDWorld scenes with PyImpact impact sounds, passive then interactive | Meets the L3 exit bar: violation-of-expectation accuracy beats the baseline; material and mass relations lower the surprise of impacts | A6.4 |
| **B15** | Does the cell graduate level L4? | SoundSpaces 2.0 houses: navigation to image and sound goals, unseen houses held out | Meets the L4 exit bar; reported next to AVJ-WM-B | A2.1 |
| **B16** | Does the cell graduate level L5? | Transcripts as a third stream; a language renderer from the world model; text worlds through the renderer | Defined when L4 graduates; the prompted-SLM cell is the reference | A2.4 |
| **B17** | Does a colony graduate level C0? | A/V bus only. Tiled video: each cell watches one tile of the same W0 video. Split-view AV Petri: one cell hears and one sees | A cell's surprise on objects entering its tile falls when it receives its neighbour's Express; the colony beats the best single cell at equal total compute | A4.5 |
| **B18** | Does a colony graduate level C1? | Latent bus added, aligned on scenes shared over the A/V bus (B7). Tiled video, Multi-Agent Craftax and split-view AV Gridworlds | The latent bus matches or beats the A/V bus at a fraction of the bytes; beats the best single cell at equal total compute; specialization measured as in A4.1 | A4.1, A4.5 |
| **B19** | Does a colony graduate level C2? | Symbol bus added: graph fragments accepted only if they lower the receiver's own surprise. Split-view AV Gridworlds with rules no single cell observes; Melting Pot substrates | Cross-verified consensus finds the hidden rules and beats majority voting; Melting Pot scenario scores beat the colony baseline | A4.2, A4.3, A4.4 |
| **B20** | Does a swarm graduate level C3? | Several cells in SoundSpaces houses, with scheduled changes at every lower level | After each change the swarm recovers faster than with consensus, selection or sleep consolidation switched off | A5.5 |
| **B21** | Does a cell graduate level W0? | Natural video with sound, 64×64 tiles at several scales; no body; Express renders the predicted next tick | Latent prediction beats copying the last tick at horizons of 0.5, 1 and 2 s on held-out videos and sources; rendered predictions beat copy-last too | A0.1 |
| **B22** | What does each colony bus add? | At C0–C2, the same colony with the A/V bus, the latent bus and the symbol bus switched on in turn, at equal compute; an arm where cells may learn their own signals inside the A/V bus | No pass mark: report surprise reduction and consensus accuracy per byte and per tick of latency for each bus | A4.3, A4.4 |
| **B23** | Does a swarm graduate level C4? | A video call with a person: gateway, receptor, integrator and effector cells; Drive from the conversation | First, the swarm's rendered predictions of the call beat a single cell's; conversation criteria are defined when L5 graduates | A5.5 |

**B3's setup and thresholds on AV input.** The context is the previous tick, the action and the graph slice. With a longer history the model could infer the rule from an earlier meal and leave the graph nothing to add; longer histories are a later comparison. The B0 thresholds were written for text streams, so B3 measures them as follows, on streams with a known `H_true` (AV Petri, null replay, deterministic and random), after 200 start-up steps:

- Spearman correlation of latent S with `H_true`, pooled over the non-change streams, at least that of the LM scorer on text renderings of the same episodes.
- Mean S on the deterministic stream, above a floor the charter fixes (a Gaussian likelihood has no natural zero), at most 0.1 × the std of S on the random stream.
- With the old rule left in the graph, a rule change is seen within 3 foods of the ruled colour against the unchanged twin stream, not after the LM, on every seed, and with no alarm before the change.
- Per-step time at most 10% of the LM scorer's.

B8 trains only the new layers, so its result shows what joint-embedding training adds to the pretrained base. B1 and B8 train separate embedding spaces. B8 is meant as the text side of B1's: once both have run, its outputs are aligned with B1's transcript side, and paired inputs (the same sentences, and rendered petri frames with their text) should retrieve each other well above chance.

B9 uses AV Petri from Build R0: an image of the grid, the food and the energy, with the underlying state known. C0 and A4.5 use it for cells with partial views.

AV Petri's sight-only and sound-only rule variants (Build R0) take the place of the multisensory dish from L0 on.

## Decision gates

| Gate | Outcome | Action |
|---|---|---|
| B0 (about 2 weeks) | Pass | Latent scorer becomes a supported `Scorer`; Track A reports both scorers in A0.3/A0.5 |
| | Fails on correlation, wins on cost | Latent scorer as a cheap pre-filter; escalate to the LM scorer on high surprise |
| | Fails | The owner reviews whether Track B stays the main line; no experiment changes model |
| B3 + B4 | Pass | Continue to B6 and B11 on AV Petri; the Track A cell is kept as the comparison arm |
| | B3 fails after 3 rounds | The owner reviews the plan; A1.3.1 shows whether the problem is the substrate or the thesis |
| B2 + B5 | Pass | SLMs leave the Perceive and Model stages of the default cell; they stay for language-facing actions and in the comparison arm |
| B6 | Pass | Latent Decide replaces prompted Decide |
| B7 | Pass | Latent alignment becomes the default consensus substrate from C1 on |
| B11 | Pass | The cell is the L0 baseline; levels L1 and C0 open |
| B12, B13, B14, B15, B16, B17, B18, B19, B20, B21, B23 | Pass | The graduating agent becomes that level's baseline and the next level opens (environments.md) |

**B0, decided 2026-12-30.** Series `b0-s3` passed its thresholds with an adaptive word-level scorer. It does not count as the latent gate: its thresholds become part of B3's pass criteria, met by the frozen world model on AV Petri. A0.3 and A0.5 keep the LM scorer alone.

**Proposed, not approved.** Before the hybrid cell drops the LM scorer, its world model, with weights frozen, should also (a) meet the B0 thresholds and (b) report excess bits, through a decoder or a code length over observations. B3's thresholds check only where ΔS is positive and have no minimum effect size (`amoeba-lab` `charter/b3`: `workflows/experiment/series/b3/CHARTER.md`).

## Risks

- **Theory may not transfer.** The guarantees need conditions that text grid worlds may not meet, and two rebuttals already target the Platonic proof. B0 tests the practical claim directly.
- **No prior knowledge.** A latent cell knows only its pretraining rollouts. Track A's SLMs know that food is good and walls block. The hybrid cell keeps that prior in the writer's proposals.
- **Units.** Latent NLL is not bits per observation token; excess bits need a decoder. The B0 word scorer avoids this by pricing words, but its costs have not been checked to form a normalized distribution.
- **One result, for another model.** The only Track B pass is B0's, and not for the design's world model. B3 is the first test of whether a frozen model and a graph do what the design needs.
- **Training on the scored stream.** A scorer that updates on the stream can learn a rule in its weights and leave the graph nothing to earn.
- **Invariant encoders.** A JEPA encoder is rewarded for discarding what cannot be predicted, while S should be high on unpredictable content. The B0 series used a spelling autoencoder instead for this reason; the concern has not been tested (`amoeba-lab` `exp/b0-s3`: `docs/logbook/b0.md`, round 1).
- **Dependency weight.** PyTorch stays in an optional group behind existing interfaces.
- **Data.** Three-stream data with aligned transcripts needs a dataset choice and a licensing check before B1.
- **Surprise gaming.** Frozen encoder targets close one route; the fidelity guard must cover the latent path through B2's decoder.
