# Target architecture: latent PMDA

This is the cell Amoeba is aiming for. The v0 harness in `src/amoeba/agent.py` implements the same loop with prompted off-the-shelf models (Track A); this document specifies the version built from custom models (Track B, [custom-models-track.md](custom-models-track.md)). Both share the relational world model, the genome/soma split and the surprise-gated Model stage described in [architecture.md](architecture.md).

Status: design. None of the networks specified here (`E_θ`, `F_φ`, `π_ψ`, `R_ω`, `R_av`) is built. The scorer that passed B0 is a different model ([custom-models-track.md](custom-models-track.md), Where it stands).

The encoder and world model may start from pretrained weights where a suitable base exists; training them from scratch is not required (see the [roadmap goal](roadmap.md#goal-and-hypotheses)).

## Cell interface

A cell is a box with sensory streams in and effector streams out. Every environment, from AV Petri to a SoundSpaces house, reaches the cell only through this interface; an environment adapter does the translation.

| Direction | Stream | Form | Notes |
|---|---|---|---|
| In | Camera | Video frames, chunked into ticks | 64×64 at L0, larger at later levels ([environments.md](environments.md)) |
| In | Microphone | Audio samples (mono, or binaural from L4), chunked into the same ticks | An environment with no sound sends silence |
| Out | Motor | One s-expression call per tick, over the signatures the cell's body declares | How the cell acts on its world: `(move left)` |
| Out | Voice | Audio samples per tick, rendered from a latent | How the cell is heard: by other cells, people, and itself |
| Out | Display | Video frames per tick, rendered from a latent | What the cell shows: a signal to other cells, or its imagined next state for people watching |

A **tick** is the cell's unit of time: one environment step in a turn-based world, or a fixed span (0.5 s, as in AVJ-WM) in a continuous one. Internal state the cell must regulate, such as energy, reaches it through the senses too: AV Petri shows an energy bar and plays a low hum as energy falls. The **body** is part of the genome: it fixes the motor signatures (the cell's repertoire of actions) at birth, as a creature's muscles are fixed, so affordances are not a stream.

Motor, voice and display are all effectors. Motor changes the world directly; voice and display change it only through whoever perceives them. Colonies use voice and display to share what a symbol means, next to the graph fragments they exchange. Natural-language text enters only at L5, as a further input stream and a renderer, not as the cell's substrate.

## Summary

A cell is one shared encoder, one action-conditioned latent world model used three ways, and three renderers (graph edits, motor calls, voice and display).

- **Perceive** encodes the observation into latents.
- **Model** renders graph edits, each accepted only if it makes the next observation more predictable.
- **Decide** rolls the world model forward once per candidate action.
- **Act** picks the motor call whose predicted future best matches the cell's motivation, and renders voice and display from the latent it chooses to express.

Surprise is the world model's negative log-likelihood of the next latent, evaluated on the action actually taken. The predictor that scores surprise and the predictor that drives Decide are the same network.

```mermaid
flowchart TB
    CAM([Camera]) --> E
    MIC([Microphone]) --> E
    G[(Graph slice K_t)] --> E
    M[Goal exemplars from genome] --> E
    E[Shared encoder E_θ<br/>frozen while awake] --> ZK[Z_k] & ZP["H_t (z_p)"] & ZM[z_m]
    ZK --> F
    ZP --> F
    F[World model F_φ<br/>frozen while awake] --> S[Surprise S, S_base, ΔS]
    F -- ẑ per candidate action --> SEL[Select a* = argmin G a]
    ZM -- preferred state --> SEL
    S --> W[Graph writer π_ψ]
    W -- edits that clear ΔJ --> G
    SEL --> A[Act]
    A --> MOT([Motor: s-expression call])
    A --> VOI([Voice: audio])
    A --> DIS([Display: video])
```

## Notation and data structures

| Symbol | Meaning | Lives in |
|---|---|---|
| `o_t = (v_t, u_t)` | one tick of input: camera frames `v_t` and microphone samples `u_t`; a text stream is added at level L5 ([environments.md](environments.md)) | environment |
| `y_t = (a_t, ν_t, ι_t)` | one tick of output: motor call `a_t`, voice samples `ν_t`, display frames `ι_t` | cell |
| `Σ` | the body's motor signatures; `A_t ⊆` the calls they allow at t | genome |
| `V` | the cell's vocabulary: indices `0…|V|−1`, each with a learned embedding and an optional human label | genome (size cap), soma (contents) |
| `E_θ` | shared encoder | genome (weights ref) |
| `H_t ∈ R^{n×d}`, `z_t` | token latents and pooled latent of `o_t`; `z_p = z_t` | soma (cache) |
| `G_t` | knowledge graph (the existing `entity` and `relation` tables) | soma (SQLite) |
| `K_t = Ret(G_t, H_t)` | retrieved slice, as s-expressions over vocabulary indices | transient |
| `Z_k = E_θ(K_t)` | token latents of the slice (a set, not one vector) | transient |
| `z_a = E_θ(a)` | latent of a candidate motor call, encoded by the symbol stem | transient |
| `z_m` | motivation: the preferred-observation latent | soma, set by genome |
| `F_φ` | action-conditioned latent world model | genome |
| `π_ψ` | graph writer | genome |
| `R_ω` | motor renderer, for calls with open arguments | genome |
| `R_av` | voice and display renderer | genome |
| `B` | replay buffer of `(H_t, Z_k, a_t, H_{t+1})` | soma |

Two additions to the current data model:

- **Latent cache in the replay buffer**, so any past window can be rescored against a candidate graph without re-encoding observations. This is what makes edit evaluation cheap.
- **Relation embeddings**: each relation row stores `E_θ` of its s-expression (sqlite-vec), so retrieval mixes k-hop walks with nearest-neighbour search from `H_t`.
- **Vocabulary table**: one row per index, with its embedding, an optional label for people, and usage counts. Relations store indices, not words.

## Models

| Model | Architecture | Objective | Training | Self-supervised |
|---|---|---|---|---|
| Encoder `E_θ` | Video and audio stems, plus a small symbol stem for s-expressions over vocabulary indices (graph slices, goals, motor calls), into one transformer trunk; role embeddings {obs, kg, goal, action}. The symbol stem is trained as another view of the same scene, aligned with the audio-visual latents; natural-language text arrives at L5 | LeJEPA: cross-view + temporal latent prediction, SIGReg | Offline; frozen while awake; updated in sleep or between generations | Yes |
| World model `F_φ` | Transformer over `[H_≤t; Z_k; z_a]`, Gaussian head, ensemble of N heads | Gaussian NLL of the next latent, with `Z_k` and `z_a` dropped at random | Offline on rollouts; frozen while awake | Yes |
| Graph writer `π_ψ` | v0: the current prompted SLM Model stage. v1: small decoder from `(H_t, Z_k)` to s-expression edits | Maximize ΔJ per accepted edit | Sleep: rejection-sampling fine-tuning on accepted edits; later GRPO with ΔJ as reward | Yes |
| Motor renderer `R_ω` | Small decoder from `(H_t, ẑ*)` to an s-expression call; shares the writer's decoder with a different prefix. Not needed when every call can be enumerated | Inverse dynamics `log p(a_t ∣ z_t, z_{t+1})` | Offline and in sleep, on logged transitions | Yes |
| Voice and display renderer `R_av` | Small conditional decoder from a latent to an audio chunk and a frame (diffusion or a token decoder over a learned codebook) | Reconstruct observed ticks from their frozen latents | Offline on frozen latents; the encoder is not trained through it | Yes |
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

Motivation, from the drive function and the cell's internal state (energy and other homeostatic variables, which the cell senses through its camera and microphone):

```math
z_m = \sum_j w_j(\text{state}_t)\, \bar{E}_\theta(\text{goal}_j)
```

Goals are genome parameters: each `goal_j` is an exemplar, either a short audio-visual clip of a preferred state (a full energy bar, the sound of eating) or an s-expression over the vocabulary, with a weight curve `w_j` over internal state. `z_m` changes during a lifetime only because the state changes, so a cell cannot reward itself by rewriting its goals.

## Structured outputs

The graph writer and the motor renderer emit s-expressions, and the hypothesis is that this is both efficient and effective for trained decoders. Voice and display are streams, not s-expressions.

**Atoms are vocabulary indices.** Every name in an s-expression is an index into the cell's vocabulary `V`, so `(assert (at food x3))` is stored and decoded as something like `(0 (12 41 7))`. The labels used in these docs are for people: they come from the vocabulary table, and a symbol the cell made up has none until someone, or a colony, gives it one. This keeps the decoder's output space to `|V|` plus a few operators and brackets, makes the vocabulary size a genome parameter (`|V|` cap, measured in B10), and lets the writer coin a new symbol by taking a free index. Unused indices are reclaimed in sleep. Cells in a colony number their symbols differently; a shared vocabulary is a learned mapping between them (A4.4, B7).

| Output | Form (labels shown for people) | Consumer |
|---|---|---|
| Graph edit | `(assert (at food x3))`, `(weaken r17)`, nested modifiers `(at_time 7 (touches ?x1 self))` | Serialization layer → typed relation ops → store interface (SQLite now; any graph database) |
| Motor signature | `(move (dir left right))`, declared by the body | Grammar for the motor decoder, and encoded by `E_θ` as `z_a` |
| Motor call | `(move left)` | Serialization layer → environment adapter |

Why: one small grammar covers edits and motor calls, so the writer and the renderer can share a decoder and a GBNF constraint. S-expressions use fewer tokens than JSON for the same triple, which matters at 50–150M parameters. Functions and their signatures are native to the syntax. The format is taught in pretraining and fine-tuning rather than coaxed out of a prompt.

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

1. **Score.** Encode the new tick `o_{t+1}` (camera and microphone). Using the context cached at t, compute S, S_base, ΔS. Push `(H_t, Z_k, a_t, H_{t+1})` to B.
2. **Gate.** Learn, revise, knowledge or ignore, from S and ΔS, as in architecture.md.
3. **Model.** On learn or revise, `π_ψ` proposes K edits; apply the best that clears ε on W without raising J on held-out steps. On knowledge, add credit to relations in the slice.
4. **Retrieve.** k-hop walk from linked entities plus nearest relation embeddings to `H_{t+1}`; encode to `Z_k`.
5. **Motivate.** Compute `z_m` from the drive function.
6. **Decide.** For each `a ∈ A_{t+1}`, roll `F_φ` forward h steps on every ensemble head; compute `𝒢(a)`.
7. **Act.** Send `a*` on the motor stream (rendered with `R_ω` if its arguments are open). Render voice and display with `R_av` from the latent the cell expresses: by default its predicted next state `ẑ*`, so people and other cells can watch what it expects. Cache the context for the next tick.

## Learning clocks

| Clock | What changes | Objective |
|---|---|---|
| Pretraining (once) | `E_θ`, `F_φ`, `R_ω`, `R_av` | LeJEPA; `𝓛_F` with the graph dropped; inverse dynamics; reconstruction from frozen latents |
| Awake (every step) | Graph G, relation credit, replay buffer, drive state | Accept edits that raise ΔJ |
| Sleep | `π_ψ` weights; per-cell adapter on `F_φ`; graph pruning | Fine-tune on accepted edits; consolidate long-credited relations into the adapter (A6.1) |
| Generations | Genome | Mutation and selection |

The writer's weights are not learned online. Changing both the graph and the policy that writes it every step would make it impossible to attribute gains to either.

`F_φ` is frozen while awake because a predictor that kept training on the cell's stream would absorb each rule into its weights, drive ΔS to zero and leave the graph nothing to earn. The claim that memory grows outside a fixed model can only be tested if the model stays fixed. `E_θ` is frozen because an encoder trained online can lower surprise by making its own targets more predictable.

## Size and cost

Rough estimates from comparable published models, not measured. Compute assumes about 256 context tokens for latent models and, for the SLM, a 1.2B model at Q4 with about 1.5k prompt and 150 output tokens per stage.

| Component | L0–L2 cell (small synthetic worlds) | L3+ cell (natural audio-visual input) |
|---|---|---|
| Encoder `E_θ` | 1–10M | 60–150M |
| World model `F_φ`, 5-head ensemble | 5–20M | 20–50M |
| Graph writer `π_ψ` (learned) | 10–50M (vocabulary indices, not words) | 50–150M |
| Motor renderer `R_ω` | 0 for enumerable calls | same |
| Voice and display renderer `R_av` | 1–10M | 20–80M |
| Total | 20–90M | 150–430M |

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
