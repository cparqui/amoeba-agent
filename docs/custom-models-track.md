# Track B: custom models

Track B builds and trains the custom models of the target architecture, [latent PMDA](latent-pmda.md): a shared JEPA encoder, an action-conditioned latent world model, a learned graph writer and an action renderer. It runs in parallel with Track A (the harness on off-the-shelf models, Phases 0–5 of the [roadmap](roadmap.md)) and does not pause it.

Status: active. B0 has passed — series `b0-s3` (2026-12-25) met every threshold on tune and holdout, at 0.08× the LM scorer's per-step cost. The program is reframed JEPA-first below; Track A continues as prior, fidelity guard and baseline.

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

## Reframe: JEPA-first (2026-12-27)

B0's pass changes the center of gravity. The experiments no longer start from "train custom models from scratch, in parallel with the SLM harness". They start from the published results below — which already demonstrate the properties Amoeba depends on at small scale — and re-prove Track A's claims on that substrate. The re-proof cells are 1–2 orders of magnitude smaller than the prompted SLM stack (latent-pmda estimates 70–220M total, against the 1–2.6B SLMs the program runs today) and 30–100× cheaper per step. The motivation is empirical: Track A's KG track plateaued at the model ceiling (best shortfall 0.249; precision 0.59–0.69 against the 0.80 gate, stable across prompt orders and voting — see the `e0.0.1` and `e0.0.1-vote` logbooks in amoeba-lab). The ceiling is the model, not the prompt; a trained small model is the lever that moves it.

**Why this is de-risked.** Each property Amoeba needs has a published demonstration at small scale:

- **Surprise detection.** LeWorldModel (Maes et al. 2026, arXiv:2603.19312; 15M params, one GPU, two loss terms) shows a JEPA world model's prediction error reliably detects physically implausible events (violation-of-expectation probes) while staying competitive on control and planning up to 48× faster than foundation-model-based world models. B0's pass — latent scorer at 0.08× the LM scorer's per-step cost, all thresholds met on tune and holdout — is the same result inside Amoeba's harness.
- **Training stability.** LeJEPA (arXiv:2511.08544): SIGReg's isotropic-Gaussian regularizer trains a JEPA end to end with one hyperparameter, and isotropic embeddings provably minimize downstream risk; LeWM reduces this to two loss terms and trains in hours on one GPU. B1's encoder and world model adopt this recipe (the `stable-worldmodel` / `stable-pretraining` codebases) instead of inventing one.
- **Cross-cell agreement.** The Platonic Representation Theorem for JEPAs (arXiv:2610.39302): JEPAs trained apart learn the same representation up to one rotation — the theoretical basis for B7's latent consensus. Contested (arXiv:2611.16182, arXiv:2611.12137), so B7 keeps its gate.
- **Latent computation in small models.** The 2026 latent-reasoning results (latent thought flows, arXiv:2606.16222; latent-guided reasoning for small LLMs; the EMNLP 2026 survey of latent chain-of-thought) show multi-step computation in continuous latents works at small scale, often beating explicit chain-of-thought at lower cost. Supporting evidence for latent Decide (B6); Amoeba's rollouts are action-conditioned world-model rollouts, not CoT in an LLM's hidden states, so B6 still gates it.

**What gets re-proved, and where.**

| Track A claim | Latent re-proof | Grounding | Gate |
|---|---|---|---|
| Prediction error is a usable surprise signal, cheap (A0.3, A0.5) | Latent scorer replaces LM log-probs | LeWM surprise eval; `b0-s3` pass | passed (`b0-s3`) |
| Excess bits fall toward zero as the graph grows (A1.1, A1.2) | Frozen JEPA world model + `H_true` calibration streams | LeJEPA / SIGReg stability | B3, B4 |
| Memory earns its keep: ΔS > 0 on rule-governed steps (A1.3) | Graph-slice conditioning path (`Z_k` dropped at p = 0.5) | Amoeba-specific | B3 |
| Decide behaves and escapes the dark room (A2.1, A2.2, A1.4) | Latent rollouts with ensemble-disagreement curiosity | Latent-reasoning results at small scale | B6 |
| Cells trained apart agree; consensus without majority voting (A4.3, A4.4) | Latent cross-verification replaces text merging | Platonic JEPA (contested) | B7 |

**Track A's role after the reframe.** Not deprecated:

1. **World-knowledge prior.** The SLM writer proposes edits, and Track A's accepted edits are the distilled writer's training data (B5). A latent cell knows nothing beyond its pretraining rollouts; the SLM knows food is good and walls block.
2. **Fidelity guard.** A0.0-style fidelity scoring keeps running alongside latent surprise, covering the latent path through B2's decoder, so a fall in S from degenerate translations is caught (surprise gaming).
3. **Baseline.** Every re-proof is reported against the Track A measurement on the same environment and stream, and passes by matching Track A at a fraction of the cost — not by beating it on a new metric.

**What changes in the experiment order.** A0.3 and A0.5 are rescoped onto the latent scorer: B0 passed, so the scoring-cost question is now a latent-scorer question. B1, B2 and B5 anchor to the LeWM recipe rather than a from-scratch design. The hybrid cell — SLM proposals, latent scoring and Decide — is the expected path from Phase 1 on, not a contingency; the gate chain below still decides when each component swaps.

**What does not change.** The gate chain, the replace-only-where-gates-pass rule, Track A's Phases 0–5 schedule, and the excess-bits headline metric: latent NLL is not bits per observation token, and absolute numbers still need B2's decoder.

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
| Maes et al., *LeWorldModel* (arXiv:2603.19312, 2026) | Stable end-to-end JEPA world model from pixels: 15M params, 1 GPU, two loss terms, planning in under a second; prediction error reliably detects physically implausible events | Simple control tasks |
| Balestriero & LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs* (arXiv:2610.39302, Oct 2026) | JEPAs trained apart on any number of modalities learn the same representation up to one rotation, given good views; next-token prediction is a JEPA with bad views | Alignment metrics, not general capability. Challenged in arXiv:2611.16182 and arXiv:2611.12137 |

## Experiments

Each experiment gates the next one in its column. B0–B6 build a single cell; B7 is the colony question.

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
