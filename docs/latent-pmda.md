# Target architecture: latent PMDA

This is the cell Amoeba is aiming for. The v0 harness in `src/amoeba/agent.py` implements the same loop with prompted off-the-shelf models (Track A); this document specifies the version built from custom models (Track B, [custom-models-track.md](custom-models-track.md)). Both share the relational world model, the genome/soma split and the surprise-gated Model stage described in [architecture.md](architecture.md).

Status: design. None of the networks specified here (`E_θ`, `F_φ`, `π_ψ`, `R_ω`) is built. The scorer that passed B0 is a different model ([custom-models-track.md](custom-models-track.md), Where it stands).

The encoder and world model may start from pretrained weights where a suitable base exists; training them from scratch is not required (see the [roadmap goal](roadmap.md#goal-and-hypotheses)).

## Summary

A cell is one shared encoder, one action-conditioned latent world model used three ways, and two renderers.

- **Perceive** encodes the observation into latents.
- **Model** renders graph edits, each accepted only if it makes the next observation more predictable.
- **Decide** rolls the world model forward once per candidate action.
- **Act** picks the action whose predicted future best matches the cell's motivation, and renders it if the action is open-ended.

Surprise is the world model's negative log-likelihood of the next latent, evaluated on the action actually taken. The predictor that scores surprise and the predictor that drives Decide are the same network.

```mermaid
flowchart TB
    G[(Graph slice K_t)] --> E
    O([Observation o_t]) --> E
    M[Goal texts from genome] --> E
    E[Shared encoder E_θ<br/>frozen while awake] --> ZK[Z_k] & ZP["H_t (z_p)"] & ZM[z_m]
    ZK --> F
    ZP --> F
    F[World model F_φ<br/>frozen while awake] --> S[Surprise S, S_base, ΔS]
    F -- ẑ per candidate action --> SEL[Select a* = argmin G a]
    ZM -- preferred state --> SEL
    S --> W[Graph writer π_ψ]
    W -- edits that clear ΔJ --> G
    SEL --> A[Act: emit a*, render if open-ended]
    A --> ENV([Environment])
```

## Notation and data structures

| Symbol | Meaning | Lives in |
|---|---|---|
| `o_t = {o_t^m}` | observation, one part per modality m ∈ {video, audio}; a text stream is added at level L5 ([environments.md](environments.md)) | environment |
| `A_t` | affordances available at t | environment |
| `E_θ` | shared encoder | genome (weights ref) |
| `H_t ∈ R^{n×d}`, `z_t` | token latents and pooled latent of `o_t`; `z_p = z_t` | soma (cache) |
| `G_t` | knowledge graph (the existing `entity` and `relation` tables) | soma (SQLite) |
| `K_t = Ret(G_t, H_t)` | retrieved slice, rendered as s-expressions | transient |
| `Z_k = E_θ(K_t)` | token latents of the slice (a set, not one vector) | transient |
| `z_a = E_θ(a)` | latent of a candidate action, encoded from its text | transient |
| `z_m` | motivation: the preferred-observation latent | soma, set by genome |
| `F_φ` | action-conditioned latent world model | genome |
| `π_ψ` | graph writer | genome |
| `R_ω` | action renderer for open-ended actions | genome |
| `B` | replay buffer of `(H_t, Z_k, a_t, H_{t+1})` | soma |

Two additions to the current data model:

- **Latent cache in the replay buffer**, so any past window can be rescored against a candidate graph without re-encoding observations. This is what makes edit evaluation cheap.
- **Relation embeddings**: each relation row stores `E_θ` of its rendered s-expression (sqlite-vec), so retrieval mixes k-hop walks with nearest-neighbour search from `H_t`.

## Models

| Model | Architecture | Objective | Training | Self-supervised |
|---|---|---|---|---|
| Encoder `E_θ` | Video and audio stems, plus a small symbol stem for s-expressions (graph slices, goals, affordances), into one transformer trunk; role embeddings {obs, kg, goal, action}. The symbol stem is trained as another view of the same scene, aligned with the audio-visual latents; natural-language text arrives at L5 | LeJEPA: cross-view + temporal latent prediction, SIGReg | Offline; frozen while awake; updated in sleep or between generations | Yes |
| World model `F_φ` | Transformer over `[H_≤t; Z_k; z_a]`, Gaussian head, ensemble of N heads | Gaussian NLL of the next latent, with `Z_k` and `z_a` dropped at random | Offline on rollouts; frozen while awake | Yes |
| Graph writer `π_ψ` | v0: the current prompted SLM Model stage. v1: small decoder from `(H_t, Z_k)` to s-expression edits | Maximize ΔJ per accepted edit | Sleep: rejection-sampling fine-tuning on accepted edits; later GRPO with ΔJ as reward | Yes |
| Action renderer `R_ω` | Small decoder from `(H_t, ẑ*)` to an s-expression call; shares the writer's decoder with a different prefix | Inverse dynamics `log p(a_t ∣ z_t, z_{t+1})` | Offline and in sleep, on logged transitions | Yes |
| Drive function `D_g` | Fixed function in the genome | None within a lifetime | Mutation and selection | No: supplied by evolution |

World model, trained with targets from the frozen encoder and independent masks (`Z_k` dropped with p = 0.5, `z_a` with p = 0.2), so one set of weights evaluates with or without the graph and with or without an action:

```math
\mathcal{L}_F = \mathbb{E}\big[-\log p_\phi(\mathrm{sg}[E_\theta(o_{t+1})] \mid H_{\le t},\ m_k Z_k,\ m_a z_a)\big]
```

Graph writer acceptance, over a replay window W:

```math
J(G) = \sum_{i \in W} S_i(G) + \lambda\,|G|, \qquad \Delta J(\delta) = J(G) - J(G \oplus \delta)
```

An edit is accepted when ΔJ > ε on W and J does not rise on a held-out window of older steps.

Motivation, from the drive function and the cell's internal state (energy and other homeostatic variables carried in observations):

```math
z_m = \sum_j w_j(\text{state}_t)\, \bar{E}_\theta(\text{goal}_j)
```

Goal texts and weight curves are genome parameters. `z_m` changes during a lifetime only because the state changes, so a cell cannot reward itself by rewriting its goals.

## Structured outputs

All decoders in the target cell emit s-expressions, and the hypothesis is that this is both efficient and effective for trained decoders.

| Output | Form | Consumer |
|---|---|---|
| Graph edit | `(assert (at food x3))`, `(weaken r17)`, nested modifiers `(at_time 7 (touches ?x1 self))` | Serialization layer → typed relation ops → store interface (SQLite now; any graph database) |
| Affordance | Signature, e.g. `(move (dir left right))` | Grammar for the action decoder, and encoded by `E_θ` as `z_a` |
| Action | Call, e.g. `(move left)` | Serialization layer → environment |

Why: one small grammar covers edits and actions, so the writer and the renderer can share a decoder and a GBNF constraint. S-expressions use fewer tokens than JSON for the same triple, which matters at 50–150M parameters. Functions and their signatures are native to the syntax. The format is taught in pretraining and fine-tuning rather than coaxed out of a prompt.

The typed schemas sit between the text forms and everything else. JSON from Track A and s-expressions from Track B must round-trip through them without loss, because Track A's accepted edits are the writer's training data. Off-the-shelf models in Track A use JSON-schema output; they use s-expressions only if fine-tuned.

## Relation to the surprise signal

With context `c = (H_≤t, a_t)`:

```math
S_t = -\log p_\phi(z_{t+1} \mid c, Z_k), \qquad S^{\mathrm{base}}_t = -\log p_\phi(z_{t+1} \mid c), \qquad \Delta S_t = S^{\mathrm{base}}_t - S_t
```

ΔS is the pointwise mutual information between the next state and the graph slice; its expectation is `I(Z_{t+1}; Z_k | c)`. The graph writer therefore maximizes `I(future; graph | present) − λ|G|`, a minimum-description-length objective: keep exactly the relations that carry information about what happens next. This is the same model-value signal as in [architecture.md](architecture.md), measured in latent space instead of over observation tokens.

Decision scores each candidate by an expected-free-energy form, with `p_m = N(z_m, Σ_m)`:

```math
\mathcal{G}(a) = \mathbb{E}\big[-\log p_m(\hat z)\big] - \beta\, \mathrm{Var}_{\text{ensemble}}(\hat z), \qquad a^* = \arg\min_{a \in A_t} \mathcal{G}(a)
```

The first term (risk) pulls toward preferred observations. The second (information gain, from ensemble disagreement) is the curiosity term that guards against the dark room.

Latent surprise is in nats per latent dimension. It ignores detail the encoder discards, which is closer to the interface view, but it cannot be compared to `H_true` without a decoder. Excess bits remains the program's headline metric, so a latent scorer needs a decoder before it can replace the LM scorer in an experiment stated in excess bits.

## One step

1. **Score.** Encode `o_{t+1}`. Using the context cached at t, compute S, S_base, ΔS. Push `(H_t, Z_k, a_t, H_{t+1})` to B.
2. **Gate.** Learn, revise, knowledge or ignore, from S and ΔS, as in architecture.md.
3. **Model.** On learn or revise, `π_ψ` proposes K edits; apply the best that clears ε on W without raising J on held-out steps. On knowledge, add credit to relations in the slice.
4. **Retrieve.** k-hop walk from linked entities plus nearest relation embeddings to `H_{t+1}`; encode to `Z_k`.
5. **Motivate.** Compute `z_m` from the drive function.
6. **Decide.** For each `a ∈ A_{t+1}`, roll `F_φ` forward h steps on every ensemble head; compute `𝒢(a)`.
7. **Act.** Take `a*`; render it with `R_ω` as an s-expression call if open-ended. Cache the context for the next step.

## Learning clocks

| Clock | What changes | Objective |
|---|---|---|
| Pretraining (once) | `E_θ`, `F_φ`, `R_ω` | LeJEPA; `𝓛_F` with the graph dropped; inverse dynamics |
| Awake (every step) | Graph G, relation credit, replay buffer, drive state | Accept edits that raise ΔJ |
| Sleep | `π_ψ` weights; per-cell adapter on `F_φ`; graph pruning | Fine-tune on accepted edits; consolidate long-credited relations into the adapter (A6.1) |
| Generations | Genome | Mutation and selection |

The writer's weights are not learned online. Changing both the graph and the policy that writes it every step would make it impossible to attribute gains to either.

`F_φ` is frozen while awake because a predictor that kept training on the cell's stream would absorb each rule into its weights, drive ΔS to zero and leave the graph nothing to earn. The claim that memory grows outside a fixed model can only be tested if the model stays fixed. `E_θ` is frozen because an encoder trained online can lower surprise by making its own targets more predictable.

## Size and cost

Rough estimates from comparable published models, not measured. Compute assumes about 256 context tokens for latent models and, for the SLM, a 1.2B model at Q4 with about 1.5k prompt and 150 output tokens per stage.

| Component | Text-only cell | Three-stream cell |
|---|---|---|
| Encoder `E_θ` | 10–30M | 60–150M |
| World model `F_φ`, 5-head ensemble | 10–40M | 20–50M |
| Graph writer `π_ψ` (learned) | 50–150M | 50–150M |
| Action renderer `R_ω` | 0 for discrete affordances | same |
| Total | 70–220M (0.1–0.25 GB int8) | 130–350M (0.15–0.4 GB int8) |

| Per step | Track A: prompted SLM | Track B: latent |
|---|---|---|
| Model calls | 4 generations + 2 scorer prefills | 1 encoder pass + about 15 predictor passes; writer only on learn steps |
| Compute | 15–20 TFLOP | 0.2–0.5 TFLOP |
| Latency, consumer GPU | 5–15 s | 20–100 ms (writer steps 0.3–1 s) |
| Latency, CPU only | 30–90 s | 0.3–2 s |
| Weights | 0.8 GB | 0.1–0.4 GB |
| Prior world knowledge | Large, zero-shot | None beyond pretraining rollouts |

On these estimates the latent cell would be roughly 30–100× cheaper per step, and it is meant to give Decide a calibrated distribution. The SLM brings world knowledge and language without training. The tracks meet in a hybrid cell: the SLM proposes graph edits, the latent world model scores them (and drives Decide once B6 passes), and a distilled writer replaces the SLM once enough accepted edits exist.

## Weak points

| Weak point | Mitigation |
|---|---|
| Delayed credit: an edit may pay off beyond the replay window | Per-relation credit that accrues on later ΔS; retract on sustained negative credit |
| Huge discrete edit space | SLM as the proposal prior (writer v0), distilled later |
| A graph slice is a set; pooling loses which relation matters | Feed `Z_k` as tokens the predictor attends to, with role embeddings |
| No `H_true` comparison for latent surprise | Rank correlation with `H_true` (B0); decode for absolute numbers |
| Private graph codes | λ\|G\| penalty, text-anchored decoder (B2), A0.0 fidelity checks |
| Planning cost | Enumerate affordances (usually under 10), h ≤ 3; amortize later |
| Frozen predictor limits generalization to novel dynamics | Sleep adapters on `F_φ` (A2.6, A6.1) |
| The B0 recipe fails B0's test with its weights frozen | Open. B3 tests ΔS with frozen weights and the rule supplied as a graph slice |
| A JEPA encoder may discard unpredictable content, where S should be high | Open, untested; the B0 series avoided a JEPA encoder for this reason |
| One Gaussian cannot price a next state with several distinct possibilities well | Ensemble or mixture head; untested |

## Related work

| Work | Shared | Difference |
|---|---|---|
| LeJEPA (Balestriero, LeCun 2025, arXiv:2511.08544) | Encoder objective, SIGReg | No world model or memory |
| LeWorldModel (Maes et al. 2026, le-wm.github.io) | Action-conditioned JEPA predictor, planning in latent space, small | No persistent memory |
| V-JEPA 2-AC (Assran et al. 2025) | Planning toward a goal embedding in the encoder's space | No graph |
| Dreamer (Hafner et al.); TD-MPC2 (Hansen et al. 2024); MuZero (Schrittwieser et al. 2020) | Latent dynamics models used for planning | Reconstruction or extrinsic-reward objectives |
| Active inference (Friston et al.) | Preferences as a prior over observations; risk + ambiguity | Usually hand-built models |
| Plan2Explore (Sekar et al. 2020) | Ensemble disagreement as information gain | Exploration only |
| Compression progress (Schmidhuber 1991, 2009) | Reward = improvement in one's own prediction | Rewards the learner, not a memory writer |
| REALM, RETRO (Guu et al. 2020; Borgeaud et al. 2022) | Memory judged by how much it lowers prediction loss | Nothing writes memory |
| AriGraph (Anokhin et al. 2024, arXiv:2407.04363) | Graph memory for agents in text games (A2.4 baseline) | Prompted writes, no predictive acceptance |
| Platonic Representation Theorem (Balestriero, LeCun 2026, arXiv:2610.39302) | Graph slice as another view in one latent space | Assumes good views; contested |

What none of these do is write the memory as symbolic relations and accept each write by a held-out predictive test. That is the part Amoeba has to show works.
