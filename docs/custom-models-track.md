# Track B: custom models

Track B builds and trains the custom models of the target architecture, [latent PMDA](latent-pmda.md): a shared JEPA encoder, an action-conditioned latent world model, a learned graph writer and an action renderer. It runs in parallel with Track A (the harness on off-the-shelf models, Phases 0–5 of the [roadmap](roadmap.md)) and does not pause it.

Status: proposal. Nothing here is implemented.

## Why two tracks

The two tracks answer different questions and share most of their infrastructure.

| | Track A: off-the-shelf models | Track B: custom models |
|---|---|---|
| Question | Does a surprise-gated relational world model make a cell learn, and colonies cooperate? | Can small trained models make that loop 30–100× cheaper and give Decide a calibrated predictive distribution? |
| Substrate | Prompted SLMs for every stage; base-LM log-probs for surprise | JEPA encoder, latent world model, distilled writer |
| Needs training | No | Yes: pretraining, plus sleep fine-tuning |
| Strength | World knowledge and language for free | Cost, calibrated surprise, multimodality |
| Shared | Relation store, genome/soma, gating, environments, `H_true`, MLflow tracking, the `Scorer` protocol | same |

Track A's results hold whatever the substrate (E1.4, PMDA versus PDA), so they are not wasted if Track B succeeds. Track B's world model replaces Track A's scorer and Decide stage only where its gates pass.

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

Each experiment gates the next one in its column. J0–J6 build a single cell; J7 is the colony question.

| ID | Question | Setup | Pass criteria | Track A counterpart |
|---|---|---|---|---|
| **J0** | Is latent prediction error a usable surprise signal? | Tiny encoder + world model (≤ 20M) pretrained on line-world, null-replay and calibration streams | Spearman correlation of latent S with `H_true` ≥ the LM scorer's; detects injected rule changes at least as early; ≤ 10% of its per-step cost; noise floor as in E0.5 | E0.3, E0.5 |
| **J1** | Does a three-stream (audio, video, transcript) encoder learn aligned, predictive latents on consumer hardware? | Frozen pretrained stems + trained projections and predictor on talking video with speech | Cross-modal retrieval R@1 well above chance per pair; anomaly AUROC ≥ 0.9 for audio–video desync and swapped transcripts | E6.4 |
| **J2** | Can a decoder read the internal language out of latents? | Decoder from latents to s-expressions on frozen latents, scored with E0.0 data and scorers | Fidelity and consistency within 10 points of the best E0.0.1 perceiver at a fraction of its latency | E0.0.1, E1.9 |
| **J3** | Does the graph earn ΔS through the conditioning path? | Hand-written true rules as relations, frozen world model | ΔS > 0 on rule-governed steps, ≈ 0 elsewhere | E1.3 |
| **J4** | Does memory grow outside a fixed model? (central claim) | All weights frozen; hybrid writer (SLM proposals, ΔJ acceptance) over a long lifetime | Held-out excess surprise keeps falling as \|G\| grows; resetting G restores it | E1.1, E1.2 |
| **J5** | Can a learned writer replace the SLM, and are s-expressions the better output format? | Writer trained on J4's accepted edits (converted from JSON through the typed schemas); arms: s-expression vs JSON output at equal decoder size | Acceptance rate and final J match the SLM writer at a fraction of its latency. Format hypothesis holds if s-expressions match or beat JSON on validity and acceptance with fewer tokens per edit | E6.5 |
| **J6** | Does latent Decide behave? | Drive function in the genome, expected-free-energy action scoring | Passes chemotaxis and homeostasis from the behavior suite; β > 0 escapes the dark room; beats Track A's Decide at equal compute | E2.1, E2.2, E1.4 |
| **J7** | Do cells trained apart agree up to a rotation? | 3–4 cells on disjoint data or stream subsets; orthogonal Procrustes; cross-verification in latent space vs over text | Post-rotation alignment per pair; latent cross-verification matches or beats text cross-verification on E4.3's setup at lower cost | E4.3, E4.4 |

J1 and J7 need the multisensory dish (one resource visible only in images, another only in sound), built when J1 starts rather than in Phase 6.

## Decision gates

| Gate | Outcome | Action |
|---|---|---|
| J0 (about 2 weeks) | Pass | Latent scorer becomes a supported `Scorer`; Track A reports both scorers in E0.3/E0.5 |
| | Fails on correlation, wins on cost | Latent scorer as a cheap pre-filter; escalate to the LM scorer on high surprise |
| | Fails | Park Track B until Phase 6 |
| J3 + J4 | Pass | The hybrid cell becomes Track A's default from Phase 1 on |
| J2 + J5 | Pass | SLMs leave the Perceive and Model stages; Track A keeps them only for language-facing actions |
| J6 | Pass | Latent Decide replaces prompted Decide |
| J7 | Pass | Latent alignment becomes the default consensus substrate for Phase 4 |

## Risks

- **Theory may not transfer.** The guarantees need conditions that text grid worlds may not meet, and two rebuttals already target the Platonic proof. J0 tests the practical claim directly.
- **No prior knowledge.** A latent cell knows only its pretraining rollouts. Track A's SLMs know that food is good and walls block. The hybrid cell keeps that prior in the writer's proposals.
- **Units.** Latent NLL is not bits per observation token; excess bits need a decoder.
- **Dependency weight.** PyTorch stays in an optional group behind existing interfaces.
- **Data.** Three-stream data with aligned transcripts needs a dataset choice and a licensing check before J1.
- **Surprise gaming.** Frozen encoder targets close one route; the fidelity guard must cover the latent path through J2's decoder.
