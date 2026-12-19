# Track J: JEPA perception and latent surprise

A parallel research track that tests whether a Joint-Embedding Predictive Architecture (JEPA) should replace parts of the language-model substrate in a cell. It runs alongside Phases 0–2. It does not replace the roadmap: it pulls part of Phase 6 (E6.4 multimodal sensory cells, E6.5 trained encoders and decoders) forward behind cheap go/no-go gates.

Status: proposal. Nothing here is implemented.

## The question

Should Amoeba shift its core substrate from small language models (SLMs) to JEPA now?

Short answer: not wholesale, and not yet. A JEPA is a candidate for two stages, **Perceive** and the **Scorer**. It is not a candidate for **Decide**, **Act** or the relational reasoning in **Model**, because a JEPA produces latents, not text or actions. The SLM work in Phases 0–1 answers questions that are independent of the substrate (does surprise-gated relational learning beat PDA and summary memory, E1.4). Stopping it would delay the headline result without making the JEPA question any cheaper to answer.

What is worth doing now is a short spike (J0) that answers the one question that would change the plan: **is latent prediction error a better and cheaper surprise signal than LM token log-probabilities?** The Scorer is still unbuilt (`StepResult.surprise` is always `None`), so this is the moment to compare the two before either becomes sunk cost.

## Background

| Paper | Claim relevant here | Caveat |
|---|---|---|
| Balestriero & LeCun, *LeJEPA* (arXiv:2511.08544, Nov 2025) | Isotropic Gaussian embeddings minimize downstream risk; SIGReg enforces it with one trade-off hyperparameter, no stop-gradient or teacher–student tricks | Das & Chaudhari (arXiv:2611.31216) argue SIGReg cannot reach isotropy in practice and that it conflicts with the prediction loss |
| Klindt, LeCun & Balestriero, *When Does LeJEPA Learn a World Model?* (arXiv:2605.26379, May 2026) | Under stated conditions LeJEPA recovers the true latents (identifiability), so plans made in latent space match plans in the world | Guarantees assume Gaussian latents and stationary dynamics with additive noise |
| Maes et al., *LeWorldModel* (le-wm.github.io, 2026) | Stable end-to-end JEPA world model from pixels: 15M params, 1 GPU, planning in under a second | Simple control tasks |
| Balestriero & LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs* (arXiv:2610.39302, Oct 2026) | JEPAs trained separately on any number of modalities learn the same representation up to one rotation, given "good views" (two observations of the same scene). Next-token prediction is a JEPA with "bad views". A 109M text JEPA beats LMs up to 72B on cross-modal alignment metrics | Alignment metrics, not general capability. Challenged in arXiv:2611.16182 (proof vacuous under same-state pairs) and arXiv:2611.12137 (counterexamples for Gaussian-regularized JEPAs) |

Why this matters for Amoeba specifically:

- **Surprise is native.** A JEPA's training loss is prediction error in latent space. That is the Scorer's job, computed without decoding text.
- **Cheap per step.** A small encoder plus predictor forward pass is likely far cheaper than a prefill pass of a base LM over history + world-model slice. E0.3 requires scoring under 20% of step time.
- **Consensus by rotation.** If the Platonic theorem holds even roughly, cells trained apart differ by a rotation, and a cheap orthogonal Procrustes fit puts them in one space. Cross-verification (E4.3) could then happen in latent space, and the negotiated vocabulary in E4.4 could start from aligned latents instead of strings.
- **Multimodality.** Audio, video and text become three views of one scene, not three pipelines.

## Design

### Where it plugs in

The integration boundary is the existing `Scorer` protocol in `agent.py` (`async nll(context, target) -> float`) and, later, the Perceive stage. Core stays dependency-light: all JEPA code lives in a separate optional package or dependency group (`jepa = ["torch", …]`), never imported by `agent.py`.

```
observation ──► encoder ──► z_t ──┐
                                  ├──► predictor(z_<t, action) ──► ẑ_{t+1}
world-model slice (optional) ─────┘
next observation ──► encoder ──► z_{t+1}

surprise_latent = −log N(z_{t+1}; ẑ_{t+1}, Σ)     # Gaussian head; SIGReg keeps z near N(0, I)
```

A Gaussian predictive head makes latent surprise a proper NLL (nats per latent dimension), so it fits `SurpriseReport` with one caveat: it is not in the same units as `H_true`, which is defined over observations. Excess bits stay the headline metric for the LM Scorer; for the latent Scorer, J0 measures how well it **ranks** and **tracks** `H_true` instead.

`ΔS` (model value) carries over: condition the predictor on an embedding of the world-model slice and compare against the unconditioned predictor.

### Three-stream model (J1 onward)

- **Streams:** video (tubelet patches), audio (log-mel patches), text (transcript tokens), cut into aligned windows of about 2 s using word timestamps from transcription.
- **Encoders:** one small encoder per stream, each projecting into a shared latent of dimension d. Start from frozen pretrained encoders and train only projections and predictor; go end-to-end only if J1 passes.
- **Losses:**
  1. Cross-modal: predict each stream's latent from the others in the same window, masking missing streams (silence, no speech). Per-pair weights, because audio↔text aligns easily (the transcript is a lossy function of the audio) and can dominate the shared space, leaving video weakly constrained.
  2. Temporal: predict `z_{t+Δ}` from the past, plus the action once an environment provides one.
  3. SIGReg on all embeddings, single λ.
- **Text output:** a JEPA does not generate. A decoder is trained afterwards on frozen latents: project `z` into a few soft-prompt tokens for a small LM and train with next-token loss on transcripts or s-expression translations (LoRA on the LM, adapter pattern). The s-expression translation can also be treated as a fourth view during training.

### What does not change

The relational world model, genome/soma split, surprise-gated Model stage, Decide and Act, and the API all stay. In the best case for JEPA, Perceive and Scorer change substrate and the s-expression internal language becomes a decoded readout of latents rather than the only percept.

## Experiments

| ID | Question | Setup | Pass criteria | Runs alongside |
|---|---|---|---|---|
| **J0** | Is latent prediction error a usable surprise signal, cheaper than LM log-probs? | Tiny LeJEPA (≤ 20M params) trained on observation streams from the line world, the null replay environment and the calibration streams (`H_true = 0` and known random). Text observations tokenized; optionally the petri grid rendered as a small image. Compared against the LM Scorer prototype on the same streams | Spearman correlation of latent surprise with `H_true` across calibration streams ≥ that of the LM Scorer; detects injected rule changes at least as early; ≤ 10% of the LM Scorer's per-step cost on the same machine; noise floor measured as in E0.5 | E0.3, E0.5 |
| **J1** | Does a three-stream JEPA learn an aligned, predictive representation on consumer hardware? | Frozen encoders + trained projections/predictor on a public talking-video dataset with speech (or own recordings). Single consumer GPU budget | Cross-modal retrieval R@1 well above chance for all three pairs, reported per pair; mutual-kNN alignment reported; anomaly AUROC ≥ 0.9 for audio–video desync and swapped transcripts (surprise spikes where it should) | Phase 1 |
| **J2** | Can a decoder read the internal language out of latents? | Decoder from `z` to s-expressions, trained on frozen latents, evaluated on E0.0 data and scorers | Fidelity and consistency within 10 points of the best E0.0.1 perceiver at a fraction of its latency | Phase 1, E1.9 |
| **J3** | Do cells trained apart agree up to a rotation? | 3–4 cells trained on disjoint data or stream subsets; orthogonal Procrustes between each pair; cross-verification in latent space vs over decoded text | Post-rotation alignment reported per pair; latent cross-verification matches or beats text cross-verification on E4.3's setup at lower cost | Phase 3–4, feeds E4.3, E4.4 |

J1–J3 also need the **multisensory dish** (Phase 6) or an equivalent environment built earlier, with one resource visible only in images and another only in sound.

## Decision gates

| Gate | Outcome | Action |
|---|---|---|
| After J0 (target: 2 weeks) | J0 passes | Latent Scorer becomes a supported `Scorer` implementation; start J1; E0.3/E0.5 report both scorers |
| | J0 fails on correlation but wins on cost | Keep as a cheap pre-filter (score with latents, escalate to LM on high surprise) |
| | J0 fails | Park Track J; revisit at Phase 6 as planned. Cost: about 2 weeks |
| After J1 + J2 | Both pass | **Shift gears:** Perceive and Scorer move to JEPA for sensory cell types, Phase 6 E6.4/E6.5 are pulled forward, SLMs stay for Decide, Act and Model |
| | J1 passes, J2 fails | JEPA for Scorer and sensory cells only; text Perceive stays on SLMs |
| After J3 | Passes | Latent alignment becomes the default consensus substrate for Phase 4 |

The current SLM track does not pause at any gate. The only work that would be deprioritized by a "shift gears" outcome is further prompt and model tuning of the text Perceive stage for sensory inputs.

## Risks

- **Theory may not transfer.** The guarantees need conditions (Gaussian latents, stationarity, good views) that text grid worlds may not meet, and two rebuttals already target the Platonic proof. J0 tests the practical claim directly instead of relying on the theory.
- **Units.** Latent NLL is not in bits per observation token, so excess bits cannot be reported for the latent Scorer without a decoder. Mitigated by rank and tracking metrics in J0.
- **Dependency weight.** PyTorch is far heavier than the current core. Kept out of `agent.py` behind the `Scorer` protocol and an optional group.
- **Data.** Three-stream data with aligned transcripts needs a dataset choice and licensing check before J1.
- **Surprise gaming.** As with the LM Scorer, a cell could lower latent surprise by collapsing its percepts. SIGReg resists collapse during training; the fidelity guard (Phase 1) must also cover the latent path via J2's decoder.
