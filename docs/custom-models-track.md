# Track B: custom models

Track B builds and trains the custom models of the target architecture, [latent PMDA](latent-pmda.md): a shared JEPA encoder, an action-conditioned latent world model, a learned graph writer and an action renderer. **Track B is the program's main line**: B0 has passed, so a latent world model is the primary surprise substrate, and Track A experiments move onto Track B models as each gate below passes (experiment-by-experiment mapping in [reframe-review.md](reframe-review.md)). Track A (the harness on off-the-shelf models, Phases 0–5 of the [roadmap](roadmap.md)) continues alongside as the carrier of world knowledge the latent cell does not have, and Track B never pauses it.

Status: **B0 passed** (amoeba-lab branch `exp/b0-s3`, `docs/logbook/b0-s3.md`: all thresholds met on the tuning split and the held-out split; scorer code `workflows/experiment/series/b0-s3/protected/score.py`). **B2 in progress** (`exp/b2`, `docs/logbook/b2.md`: charter approved, round 1 proposed 2026-12-25, not yet run; `latency_ok` is blocked on a baseline timing). **B3 chartered** (`charter/b3`, `workflows/experiment/series/b3/CHARTER.md`: "Do not run yet", awaiting gate review and the pl-j617 graph-conditioned world model). **B1 and B4–B7 not started.** The model that passed B0 is a word autoencoder with copy/vocab/delta heads and a character-n-gram speller — not the LeJEPA encoder of latent-pmda.md (see [reframe-review.md](reframe-review.md), section 1).

## Why two tracks

The two tracks answer different questions and share most of their infrastructure.

| | Track A: off-the-shelf models | Track B: custom models |
|---|---|---|
| Question | Does a surprise-gated relational world model make a cell learn, and colonies cooperate? | Can small trained models make that loop 30–100× cheaper and give Decide a calibrated predictive distribution? |
| Substrate | Prompted SLMs for every stage; base-LM log-probs for surprise | JEPA encoder, latent world model, distilled writer |
| Needs training | No | Yes: pretraining, plus sleep fine-tuning |
| Strength | World knowledge and language for free | Cost, calibrated surprise, multimodality |
| Shared | Relation store, genome/soma, gating, environments, `H_true`, MLflow tracking, the `Scorer` protocol | same |

Track A's results hold whatever the substrate (A1.4, PMDA versus PDA), so they are not wasted if Track B succeeds. Track B's world model replaces Track A's scorer and Decide stage only where its gates pass. That replacement is under way: B0 passed, so the latent scorer is supported and A0.3/A0.5 report both scorers (roadmap, Phase 0); the remaining Track A experiments migrate as B3/B4/B6/B7 gates pass ([reframe-review.md](reframe-review.md), section 5).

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
| Maes et al., *LeWorldModel* (le-wm.github.io, 2026) | First JEPA that trains stably end-to-end from raw pixels with two loss terms (next-embedding prediction + SIGReg); ~15M params on a single GPU in a few hours; plans up to 48× faster than foundation-model-based world models | 2D/3D control tasks |
| Balestriero & LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs* (arXiv:2610.39302, Oct 2026) | JEPAs trained apart on any number of modalities learn the same representation up to one rotation, given good views; next-token prediction is a JEPA with bad views | Alignment metrics, not general capability. Challenged in arXiv:2611.16182 and arXiv:2611.12137 |

## Experiments

Each experiment gates the next one in its column. B0–B6 build a single cell; B7 is the colony question.

| ID | Question | Setup | Pass criteria | Track A counterpart | Status |
|---|---|---|---|---|---|
| **B0** | Is latent prediction error a usable surprise signal? | Tiny encoder + world model (≤ 20M) pretrained on line-world, null-replay and calibration streams | Spearman correlation of latent S with `H_true` ≥ the LM scorer's; detects injected rule changes at least as early; ≤ 10% of its per-step cost; noise floor as in A0.5 | A0.3, A0.5 | **passed** (`exp/b0-s3`, tune seeds 0–2 + held-out seeds 3–4; see [reframe-review.md](reframe-review.md)) |
| **B1** | Does a three-stream (audio, video, transcript) encoder learn aligned, predictive latents on consumer hardware? | Frozen pretrained stems + trained projections and predictor on talking video with speech | Cross-modal retrieval R@1 well above chance per pair; anomaly AUROC ≥ 0.9 for audio–video desync and swapped transcripts | A6.4 | not started (needs the multisensory dish and a dataset/licensing choice) |
| **B2** | Can a decoder read the internal language out of latents? | Decoder from latents to s-expressions on frozen latents, scored with A0.0 data and scorers | Fidelity and consistency within 10 points of the best A0.0.1 perceiver at a fraction of its latency | A0.0.1, A1.9 | in progress (`exp/b2`; round 1 proposed, not run) |
| **B3** | Does the graph earn ΔS through the conditioning path? | Hand-written true rules as relations, frozen world model | ΔS > 0 on rule-governed steps, ≈ 0 elsewhere | A1.3 | chartered (`charter/b3`; awaiting gate review) |
| **B4** | Does memory grow outside a fixed model? (central claim) | All weights frozen; hybrid writer (SLM proposals, ΔJ acceptance) over a long lifetime | Held-out excess surprise keeps falling as \|G\| grows; resetting G restores it | A1.1, A1.2 | not started |
| **B5** | Can a learned writer replace the SLM, and are s-expressions the better output format? | Writer trained on B4's accepted edits (converted from JSON through the typed schemas); arms: s-expression vs JSON output at equal decoder size | Acceptance rate and final J match the SLM writer at a fraction of its latency. Format hypothesis holds if s-expressions match or beat JSON on validity and acceptance with fewer tokens per edit | A6.5 | not started |
| **B6** | Does latent Decide behave? | Drive function in the genome, expected-free-energy action scoring | Passes chemotaxis and homeostasis from the behavior suite; β > 0 escapes the dark room; beats Track A's Decide at equal compute | A2.1, A2.2, A1.4 | not started |
| **B7** | Do cells trained apart agree up to a rotation? | 3–4 cells on disjoint data or stream subsets; orthogonal Procrustes; cross-verification in latent space vs over text | Post-rotation alignment per pair; latent cross-verification matches or beats text cross-verification on A4.3's setup at lower cost | A4.3, A4.4 | not started |

B1 and B7 need the multisensory dish (one resource visible only in images, another only in sound), built when B1 starts rather than in Phase 6.

## Decision gates

| Gate | Outcome | Action |
|---|---|---|
| B0 (about 2 weeks) | Pass | Latent scorer becomes a supported `Scorer`; Track A reports both scorers in A0.3/A0.5 — **passed 2026-12-25/26** (`exp/b0-s3`); porting the lab model into the harness as a `Scorer` is the next step |
| | Fails on correlation, wins on cost | Latent scorer as a cheap pre-filter; escalate to the LM scorer on high surprise |
| | Fails | Park Track B until Phase 6 |
| B3 + B4 | Pass | The hybrid cell becomes Track A's default from Phase 1 on |
| B2 + B5 | Pass | SLMs leave the Perceive and Model stages; Track A keeps them only for language-facing actions |
| B6 | Pass | Latent Decide replaces prompted Decide |
| B7 | Pass | Latent alignment becomes the default consensus substrate for Phase 4 |

## Risks

- **Theory may not transfer.** The guarantees need conditions that text grid worlds may not meet, and two rebuttals already target the Platonic proof. B0 tests the practical claim directly.
- **The passed model is not this document's encoder.** B0's latent model (`lab/latent/` on `exp/b0-s3`) is a word autoencoder with copy, vocabulary and delta heads plus a character-n-gram speller; it does not use SIGReg or the LeJEPA recipe of latent-pmda.md, and B0 does not test that recipe. B0 validates the surprise-signal question; the encoder objective for the main-line cell stays open (see [reframe-review.md](reframe-review.md), sections 1 and 6).
- **No prior knowledge.** A latent cell knows only its pretraining rollouts. Track A's SLMs know that food is good and walls block. The hybrid cell keeps that prior in the writer's proposals.
- **Units.** Latent NLL is not bits per observation token; excess bits need a decoder.
- **Dependency weight.** PyTorch stays in an optional group behind existing interfaces.
- **Data.** Three-stream data with aligned transcripts needs a dataset choice and a licensing check before B1.
- **Surprise gaming.** Frozen encoder targets close one route; the fidelity guard must cover the latent path through B2's decoder.
