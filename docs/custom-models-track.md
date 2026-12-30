# Track B: custom models

Track B builds and trains the custom models of the target architecture, [latent PMDA](latent-pmda.md): a shared JEPA encoder, an action-conditioned latent world model, a learned graph writer and an action renderer. It runs in parallel with Track A (the harness on off-the-shelf models, Phases 0–5 of the [roadmap](roadmap.md)) and does not pause it. No milestone of the [trajectory](roadmap.md#trajectory) waits on Track B: its parts replace Track A's when they pass their gates, making cells cheaper, or stepping in where prompted models fall short. A pretrained perceptual base is the preferred starting point wherever one fits; training from scratch is not a goal in itself.

Status: B0 passed with a word-level model that trains while it scores, not yet the latent world model described here; B2 has run one series without passing; B3 is chartered and waits for its model; the rest is not started. No Track B component is in this repository. No pretrained joint-embedding base has been selected for text observations; until one is, prompted small models are the perceptual base.

## Why two tracks

The two tracks answer different questions and share most of their infrastructure.

| | Track A: off-the-shelf models | Track B: custom models |
|---|---|---|
| Question | Does a surprise-gated relational world model make a cell learn, and colonies cooperate? | Can small trained models make that loop 30–100× cheaper and give Decide a calibrated predictive distribution? |
| Substrate | Prompted SLMs for every stage; base-LM log-probs for surprise | JEPA encoder, latent world model, distilled writer |
| Needs training | No | Yes: pretraining, plus sleep fine-tuning |
| Strength | World knowledge and language for free | Cost, calibrated surprise, multimodality |
| Shared | Relation store, genome/soma, gating, environments, `H_true`, MLflow tracking, the `Scorer` protocol | same |

Track A's results hold whatever the substrate (A1.4, PMDA versus PDA), so they are not wasted if Track B succeeds. Track B's world model replaces Track A's scorer and Decide stage only where its gates pass.

## Where it plugs in

Every Track B component enters through an interface Track A already has, so the harness never imports PyTorch:

| Component | Interface in `agent.py` |
|---|---|
| Latent world model (surprise) | `Scorer` protocol |
| Encoder + retrieval embeddings | Perceive stage; `sqlite-vec` column on `relation` |
| Graph writer | Model stage (same relation operations) |
| Latent Decide + action renderer | Decide and Act stages |

S-expressions are a Track B format: the trained decoders emit them for graph edits and actions, and a serialization layer turns them into typed operations for the store interface and the environment (see Structured outputs in [latent-pmda.md](latent-pmda.md)). Track A's prompted SLMs keep JSON-schema output.

Track B code lives in its own package with an optional `models` dependency group (PyTorch and friends). The hybrid cell, the point where the tracks meet, uses the SLM Model stage as the writer's proposal prior with Track B's scorer and Decide.

## Background

| Paper | Claim relevant here | Caveat |
|---|---|---|
| Balestriero & LeCun, *LeJEPA* (arXiv:2511.08544, Nov 2025) | Isotropic Gaussian embeddings minimize downstream risk; SIGReg enforces it with one hyperparameter and no training tricks | Das & Chaudhari (arXiv:2611.31216) argue SIGReg cannot reach isotropy in practice and conflicts with the prediction loss |
| Klindt, LeCun & Balestriero, *When Does LeJEPA Learn a World Model?* (arXiv:2605.26379, May 2026) | Under stated conditions LeJEPA recovers the true latents, so plans in latent space match plans in the world | Assumes Gaussian latents and stationary dynamics with additive noise |
| Maes et al., *LeWorldModel* (le-wm.github.io, 2026) | Stable end-to-end JEPA world model from pixels: 15M params, 1 GPU, planning in under a second | Simple control tasks |
| Balestriero & LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs* (arXiv:2610.39302, Oct 2026) | JEPAs trained apart on any number of modalities learn the same representation up to one rotation, given good views; next-token prediction is a JEPA with bad views | Alignment metrics, not general capability. Challenged in arXiv:2611.16182 and arXiv:2611.12137 |

## Experiments

Each experiment gates the next one in its column. B0–B6 build a single cell; B7 is the colony question. B1 and B8–B10 form the perception line, which runs in parallel and which nothing else waits on.

| ID | Question | Setup | Pass criteria | Track A counterpart |
|---|---|---|---|---|
| **B0** | Is latent prediction error a usable surprise signal? | Tiny encoder + world model (≤ 20M) pretrained on line-world, null-replay and calibration streams | Spearman correlation of latent S with `H_true` ≥ the LM scorer's; detects injected rule changes at least as early; ≤ 10% of its per-step cost; noise floor as in A0.5 | A0.3, A0.5 |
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
| | Fails | Park Track B until Phase 6 |
| B3 + B4 | Pass | The hybrid cell becomes Track A's default from Phase 1 on |
| B2 + B5 | Pass | SLMs leave the Perceive and Model stages; Track A keeps them only for language-facing actions |
| B6 | Pass | Latent Decide replaces prompted Decide |
| B7 | Pass | Latent alignment becomes the default consensus substrate for Phase 4 |

## Risks

- **Theory may not transfer.** The guarantees need conditions that text grid worlds may not meet, and two rebuttals already target the Platonic proof. B0 tests the practical claim directly.
- **No prior knowledge.** A latent cell knows only its pretraining rollouts. Track A's SLMs know that food is good and walls block. The hybrid cell keeps that prior in the writer's proposals.
- **Units.** Latent NLL is not bits per observation token; excess bits need a decoder.
- **Dependency weight.** PyTorch stays in an optional group behind existing interfaces.
- **Data.** Three-stream data with aligned transcripts needs a dataset choice and a licensing check before B1.
- **Surprise gaming.** Frozen encoder targets close one route; the fidelity guard must cover the latent path through B2's decoder.
