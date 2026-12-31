# Track B: custom models

Track B builds and trains the custom models of the target architecture, [latent PMDA](latent-pmda.md): a shared JEPA encoder, an action-conditioned latent world model, a learned graph writer and an action renderer. It is the main line of the program: its gates set the order of work, and experiments move to its models as the gates pass. Track A (the harness on off-the-shelf models, Phases 0–5 of the [roadmap](roadmap.md)) is the stand-in and baseline until then, and does not stop while a gate is open.

## Where it stands (2026-12-27)

No Track B component is in this repository or used by the harness. Records are in `amoeba-lab`, on the branch named.

| Experiment | State | Record (branch: path) |
|---|---|---|
| B0 | Series `b0-s3` met all five thresholds on the tuning and held-out splits with a word-level code-length scorer that updates its weights while it scores. It is not the latent world model described here. With weights frozen (a diagnostic the series did not score; scored in [reframe-review.md](reframe-review.md), tuning split) it detects no change, and its pooled correlation falls from 0.91 to between 0.04 and 0.39 over four pretraining runs (LM: 0.38) | `exp/b0-s3`: `docs/logbook/b0-s3.md`, `workflows/experiment/series/b0-s3/rounds/03/` |
| B2 | Series built; the branch holds no scored round | `exp/b2`: `docs/logbook/b2.md`, `workflows/experiment/series/b2/rounds/01/run.log` |
| B3 | Charter ready for review; its graph-conditioned frozen world model is not built | `charter/b3`: `workflows/experiment/series/b3/CHARTER.md` |
| B1, B4–B7 | No series branch | |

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

Each experiment gates the next one in its column. B0–B6 build a single cell; B7 is the colony question. B1 and B8–B10 form the perception line, which runs in parallel and which nothing else waits on.

| ID | Question | Setup | Pass criteria | Track A counterpart |
|---|---|---|---|---|
| **B0** | Is latent prediction error a usable surprise signal? | Tiny encoder + world model (≤ 20M) pretrained on line-world, null-replay and calibration streams (series `b0-s3` also used invented template streams) | Spearman correlation of latent S with `H_true` ≥ the LM scorer's, pooled over the non-change streams; mean S on the deterministic stream ≤ 0.1 × the std of S on the random stream; a rule change seen within 3 red foods against the unchanged twin stream, not after the LM, on every seed; no alarm before the change; ≤ 10% of the LM scorer's per-step time. Steps 0–199 are start-up and set neither detection bar nor alarm limit | A0.3, A0.5 |
| **B1** | Does a three-stream (audio, video, transcript) encoder learn aligned, predictive latents on consumer hardware? | Frozen pretrained stems + trained projections and predictor on talking video with speech | Cross-modal retrieval R@1 well above chance per pair; anomaly AUROC ≥ 0.9 for audio–video desync and swapped transcripts | A6.4 |
| **B2** | Can a decoder read the internal language out of latents? | Decoder from latents to s-expressions on frozen latents, scored with A0.0 data and scorers | Fidelity and consistency within 10 points of the best A0.0.1 perceiver at a fraction of its latency | A0.0.1, A1.9 |
| **B3** | Does the graph earn ΔS through the conditioning path? | Hand-written true rules as relations, frozen world model | ΔS > 0 on rule-governed steps, ≈ 0 elsewhere | A1.3 |
| **B4** | Does memory grow outside a fixed model? (central claim) | All weights frozen; hybrid writer (SLM proposals, ΔJ acceptance) over a long lifetime | Held-out excess surprise keeps falling as \|G\| grows; resetting G restores it | A1.1, A1.2 |
| **B5** | Can a learned writer replace the SLM, and are s-expressions the better output format? | Writer trained on B4's accepted edits (converted from JSON through the typed schemas); arms: s-expression vs JSON output at equal decoder size | Acceptance rate and final J match the SLM writer at a fraction of its latency. Format hypothesis holds if s-expressions match or beat JSON on validity and acceptance with fewer tokens per edit | A6.5 |
| **B6** | Does latent Decide behave? | Drive function in the genome, expected-free-energy action scoring | Passes chemotaxis and homeostasis from the behavior suite; β > 0 escapes the dark room; beats Track A's Decide at equal compute | A2.1, A2.2, A1.4 |
| **B7** | Do cells trained apart agree up to a rotation? | 3–4 cells on disjoint data or stream subsets; orthogonal Procrustes; cross-verification in latent space vs over text | Post-rotation alignment per pair; latent cross-verification matches or beats text cross-verification on A4.3's setup at lower cost | A4.3, A4.4 |
| **B8** | Do trained joint-embedding layers over a pretrained text model beat using that model directly? | Frozen pretrained small text model; a projection and an action-conditioned predictor trained with the LeJEPA objective (SIGReg) on environment streams with varied rules, evaluation seeds excluded | Proposed, to be fixed at charter: with all weights frozen, latent S ranks `H_true` within each environment at least as well as the pretrained model's own log-probabilities on the same context, detects rule changes no later, and costs no more per step | A0.5, A6.5 |
| **B9** | How fast does a cell's ability fall as input resolution is reduced? | A rendered petri dish with known state; a frozen small pretrained vision model with a small trained readout; images downsampled or cropped in steps | No pass mark: report accuracy of the recovered state (positions, food colour, energy) and time per step against resolution, and where accuracy drops sharply | A6.4 |
| **B10** | What is the smallest useful vocabulary of words and relations? | Pretrained text models on environment observations, with the words in observations and the relations in the ontology restricted in steps; the model's token vocabulary is unchanged | No pass mark: report excess bits and knowledge-graph precision and recall against vocabulary size, and where they drop sharply | A1.9, A4.4 |

B8 trains only the new layers, so its result shows what joint-embedding training adds to the pretrained base. B1 and B8 train separate embedding spaces. B8 is meant as the text side of B1's: once both have run, its outputs are aligned with B1's transcript side, and paired inputs (the same sentences, and rendered petri frames with their text) should retrieve each other well above chance.

B9 builds the rendered petri dish when it starts: an image of the grid, the food and the energy, with the underlying state known. A4.5 later uses it for cells with partial views.

B1 and B7 need the multisensory dish (one resource visible only in images, another only in sound), built when B1 starts rather than in Phase 6.

## Decision gates

| Gate | Outcome | Action |
|---|---|---|
| B0 (about 2 weeks) | Pass | Latent scorer becomes a supported `Scorer`; Track A reports both scorers in A0.3/A0.5 |
| | Fails on correlation, wins on cost | Latent scorer as a cheap pre-filter; escalate to the LM scorer on high surprise |
| | Fails | The owner reviews whether Track B stays the main line; no experiment changes model |
| B3 + B4 | Pass | The hybrid cell becomes the default cell from Phase 1 on, in environments its world model was pretrained for; the Track A cell is kept as the comparison arm |
| | Either fails | The owner reviews whether Track B stays the main line; Phase 1 stays on Track A models |
| B2 + B5 | Pass | SLMs leave the Perceive and Model stages of the default cell; they stay for language-facing actions and in the comparison arm |
| B6 | Pass | Latent Decide replaces prompted Decide |
| B7 | Pass | Latent alignment becomes the default consensus substrate for Phase 4 |

**B0 on 2026-12-27.** Series `b0-s3` passed its thresholds. Whether that counts as the Pass row above is the owner's call, because the scorer that passed does not compute latent prediction error. Until that is decided, A0.3 and A0.5 use the LM scorer alone.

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
