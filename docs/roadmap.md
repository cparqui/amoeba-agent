# Roadmap

Build phases and research tracks for Amoeba. Each phase adds the code and environments needed to run a group of experiments from the research agenda. Experiment IDs start with their track: Track A experiments are `A<phase>.<n>` (A0.0, A1.4, …), Track B experiments are `B<n>` (B0, B1, …). Experiments may have a further level (A0.0.1, A0.0.2) for variants of one question. Track A IDs were previously written `E<phase>.<n>` with the same numbers; MLflow experiment names, run directories and `amoeba-lab` series keep their original lowercase names (`e0.0-translation`, `runs/e0.0`) so logged history stays continuous. the experiment workflow, its series (one per experiment, named the same), gold data, scorers and logbooks live in the separate `amoeba-lab` repository (https://github.com/cparqui/amoeba-lab), which depends on this one for the model backends in `experiments/translation/`.

Environments live under `environments/src/amoeba_environments/`.

## Main line: Track B

The target cell is [latent PMDA](latent-pmda.md): a shared JEPA encoder, an action-conditioned latent world model used for both surprise and Decide, a graph writer accepted by predictive gain, and an action renderer. Track B builds it and is the main line of the program: its gates set the order of work, and Track A experiments move to Track B models as those gates pass.

- **Track B: custom models (main line).** Experiments B0–B7 in [custom-models-track.md](custom-models-track.md). It pretrains the encoder and world model, then distills the writer, and swaps each component into the harness through an existing interface (`Scorer`, Perceive, Model, Decide).
- **Track A: the harness on off-the-shelf models (stand-in and baseline).** Its experiments are Phases 0–5 below. Until a Track B component passes the gate for a role, a prompted small language model fills that role, and surprise comes from a base model's log-probabilities. Track A is the running system, what Track B is compared against and the source of the writer's training edits. It does not stop while a gate is open.

**Moving an experiment.** A Track A experiment moves to a Track B model only when the component that fills the role has passed its gate. It then runs on the Track B cell, with the Track A cell as the comparison arm.

**Where this stands (2026-12-27).** No experiment in Phases 0–6 runs on a Track B model. B0 series `b0-s3` met its thresholds, but with a word-level code-length scorer that keeps training on the stream it scores, not with the latent world model of the design ([reframe-review.md](reframe-review.md)).

The tracks meet first in a **hybrid cell**: Track A's SLM proposes graph edits and Track B's world model scores them. The same world model drives Decide once B6 passes.

**Order of work** (proposed from the gate dependencies; the owner sets priority):

1. Decide what B0 showed. If it counts as a pass, port the scorer behind `Scorer` and report it in A0.3 and A0.5.
2. B3: review its charter and build the graph-conditioned frozen world model it needs. It is the first test of the central design.
3. Build Phase 1's surprise gating and replay-window edit acceptance, which B4's hybrid writer runs on. Then B4. B3 and B4 together gate the hybrid cell.
4. B2 can run alongside the above. B5, B6 and B7 follow their dependencies; B1 waits on a dataset choice.

| Track B experiment | Question | Gates | Runs alongside |
|---|---|---|---|
| B0 | Is latent prediction error a usable surprise signal, cheaper than LM log-probs? (about 2 weeks) | Latent `Scorer` | A0.3, A0.5 |
| B1 | Does a three-stream (audio, video, transcript) encoder learn aligned, predictive latents on consumer hardware? | Multisensory cells | Phase 1, A6.4 |
| B2 | Can a decoder read s-expressions out of latents at A0.0.1 fidelity? | Latent Perceive | A0.0.1, A1.9 |
| B3 | Does the graph earn ΔS through the conditioning path? | Hybrid cell | A1.3 |
| B4 | Does memory keep improving prediction as the graph grows around frozen weights? | Hybrid cell | A1.1, A1.2 |
| B5 | Can a learned writer replace the SLM Model stage? | Latent Model stage | A6.5 |
| B6 | Does latent Decide pass the behavior suite and escape the dark room? | Latent Decide | A2.1, A2.2, A1.4 |
| B7 | Do cells trained apart agree up to a rotation, enabling latent cross-verification? | Latent consensus | A4.3, A4.4 |

## Phase 0: Harness and baselines

*Each phase states which models run its experiments now and which gate changes that. Phases 0–5 are built in the Track A harness, which Track B components plug into.*

Get the loop running end to end and measure its cost before measuring learning.

**Models.** Off-the-shelf models run this phase. A0.0.1 has a Track B counterpart, B2, which has no scored run. A0.3 and A0.5 keep the LM scorer as their main arm: the loop needs S with and without the model, and the B0 word scorer takes no model as input. That scorer is a second arm for S alone once it is ported from `amoeba-lab` and counted as B0's pass. The other experiments measure the running cell and are measured again when a stage is swapped.

**Deliverables**
- `experiments/translation/`: the standalone A0.0 runs (no harness) that test whether local models can turn observations into knowledge-graph triples, and set up the first local llama.cpp models. A0.0.1 gives the model an ontology and an entity registry; A0.0.2 leaves the vocabulary open. The first A0.0 run (s-expression syntax, open lexicon) is the baseline for both. Syntax is a measured factor in A0.0, not a Track A commitment: the harness uses JSON-schema output, and s-expressions belong to Track B's trained decoders unless an SLM is fine-tuned (see Structured outputs in [architecture.md](architecture.md))
- PMDA loop in `agent.py`: stages, SQLite store, k-hop retrieval, relation operations
- Scorer backed by a llama.cpp server (prompt log-probabilities), with content-token masking
- `server.py`, `client.py`, `cli.py` implemented
- Per-step logging: percept, relation operations, surprise report, per-stage latency and tokens
- Genome loading from YAML with a `default` program

- Benchmark harness: concurrent cells per machine, resident memory and disk size per cell

**Environments**
- `petri/`: a minimal grid world with energy, movement and eating, and one hidden rule. Exposes `H_true` for each observation.
- A null environment that replays a fixed observation stream, for repeatable benchmarks.
- Calibration streams: fully deterministic (`H_true = 0`) and fully random (known `H_true`).

Observations are stochastic, so raw surprise cannot reach zero: every learning result is reported as excess bits (S − `H_true`), which is why each environment must expose `H_true`.

**Exit criteria**
- A0.0.1 KG construction with a given ontology: a local model that is given the ontology (relation names, descriptions, argument types, synonyms) and a retrieved entity registry reconstructs the knowledge graph of a statement, with parse rate and ontology conformance ≥ 95%, precision and recall ≥ 0.8 and paraphrase consistency ≥ 0.8 on held-out text, or a decision to put a fine-tuned perceiver on the critical path. A0.0 fidelity is also the constraint against surprise-gaming: once scoring happens in the internal language (multimodal percepts are scored after Perceive translates them into the internal language), a cell could lower S by translating into bland, predictable expressions, so translation fidelity must hold alongside any drop in surprise
- A0.0.2 KG construction with an open vocabulary: the same task with no ontology, so the model invents relation names. Reported as the cost of open vocabulary against A0.0.1 (gaps in precision, recall and consistency, and whether the lexicon converges). No pass mark
- A0.1 Loop latency per stage: stable latency distributions; dominant stage identified
- A0.2 Throughput and per-stage routing: a default routing configuration recorded
- A0.3 Scoring cost versus generation cost: scoring under 20% of step time with the LM scorer (the B0 word scorer is reported beside it once ported)
- A0.4 Prompt ordering and cache reuse: an ordering and S_base sampling rate where ΔS costs under 25% extra
- A0.5 Scorer noise floor and calibration: scorer chosen; LM scorer noise well under 0.1 bits per token (the B0 word scorer is reported beside it once ported; no noise bar is set for it)
- A0.6 World-model growth: sublinear growth with decay; context tokens plateau within budget
- A0.7 Memory footprint per cell: cost curve recorded for sizing Phase 3–5 populations

## Phase 1: Single-cell learning

**Models.** Track A today. When B3 and B4 pass, these experiments run on the hybrid cell (its world model pretrained for their dishes), with the Track A cell as the comparison arm. A1.3 is the question B3 asks first, with a hand-written rule. A scorer used here has fixed weights within a lifetime ([design principle 6](architecture.md)): one that trains on the stream can learn the rule itself, which rules out the B0 recipe as it stands. A1.2, A1.5 and A1.8 are stated in excess bits, so they also need a scorer that reports bits per observation, which a latent world model alone does not.

**Deliverables**
- Surprise gating (learn / revise / knowledge / ignore) and edit acceptance on a replay window, with a held-out check and size penalty λ
- Per-relation credit from sampled leave-one-out scoring
- Relevance-weighted surprise with weights in the genome
- Ablation switches: no Model stage (PDA), full-history memory, summary memory
- Evaluation scripts: excess-bits curves, credit reports, graph-overlap comparison between cells
- Fidelity guard: A0.0-style fidelity scoring of Perceive's translations runs alongside surprise, so a fall in S from degenerate translations is detected

**Environments**
- Petri variants with 1, 3 and 5 hidden rules, conditional rules, and irreducibly random events
- Rule-change dish: rule A for the first half of life, rule B for the second, with A-probes
- Distractor dish: mostly energy-irrelevant observation content plus a few relevant cues

**Exit criteria**
- A1.1 Surprise curve with one hidden rule: S falls over the lifetime and the rule appears in the model
- A1.2 Excess bits toward zero: excess bits fall toward zero without going negative
- A1.3 Model value on low-surprise steps: ΔS positive on rule-governed low-surprise steps
- A1.4 PMDA versus alternatives at equal compute: PMDA beats PDA and summary memory (headline result)
- A1.5 Size penalty sweep: an intermediate λ minimizes held-out excess bits
- A1.6 Forgetting under rule change: the held-out check limits forgetting
- A1.7 Relevance-weighted versus uniform surprise: equal or higher fitness with a smaller model
- A1.8 Ontology divergence: similar excess bits across cells with low graph overlap
- A1.9 Ontology construction: starting from the seed ontology, a cell that proposes, merges and retires relations matches the knowledge-graph quality of a fixed hand-written ontology at equal ontology size (measured as precision and recall of its graph on held-out text, plus the precision of its synonym merges). Builds on A0.0.1

## Phase 2: Lifetime learning and embodiment

**Models.** Decide is a prompted model until B6 passes; A2.1 and A2.2 then run on latent Decide, with prompted Decide as the comparison. A2.3 follows the default cell (B3 and B4). A2.4, A2.5 and A2.6 stay on off-the-shelf models even then: no Track B experiment pretrains for the text-game or ARC-AGI-3 environments, and A2.6 is defined on a language-model base.

**Deliverables**
- Curiosity term in Decide to avoid the dark-room problem
- Sleep phase: merge, decay, prune, and form relations about relations
- Third-party environment adapters and baselines (AriGraph-style memory, graph-exploration baseline)
- Minimal LoRA training script (peft) on a frozen 0.6–1B base, for A2.6

**Environments**
- Behavior-suite dishes: chemotaxis, avoidance, homeostasis, habituation, association, each with scripted-optimal and random reference policies
- Dark-room dish: a safe, unchanging corner and a riskier, food-rich open area
- Long-lifetime dishes with 3 or more rules for 50,000-step runs
- TextWorld adapter (comparison with AriGraph)
- ARC-AGI-3 adapter for the public games

**Exit criteria**
- A2.1 Amoeba behavior suite: criterion reached on all five; PMDA beats PDA on habituation and association
- A2.2 Dark room and curiosity: a positive curiosity weight maximizes fitness
- A2.3 Sleep consolidation: size stays bounded with no rise in excess bits
- A2.4 Second embodiment, text games versus AriGraph: PMDA matches or beats it at small model sizes
- A2.5 Third embodiment, ARC-AGI-3: more levels or fewer actions than the exploration-only baseline
- A2.6 Verified vs unverified consolidation (mini-replication of Buehler 2026): in the line world, LoRA on a frozen 0.6–1B base trained from world-verified transitions lowers held-out excess bits, training on the cell's own unverified outputs does not, and verified + replay limits forgetting

## Phase 3: Populations and variation

**Models.** The default cell at the time: Track A today, the hybrid cell once B3 and B4 pass. A3.2's prompt-rewrite and model-routing operators apply only to stages that are still prompted models.

**Deliverables**
- Fission with asymmetric partition of the relation store
- Genome mutation operators: numeric perturbation, LLM prompt rewrites, model-routing swaps, evolvable mutation rate
- Horizontal transfer and recombination
- Archive with quality-diversity selection (MAP-Elites style)

**Environments**
- Population dish: many cells, shared resources, energy-gated division and death; stable and periodically changing variants; more than one way to survive
- Neighbor messaging within the population dish, for horizontal transfer

**Exit criteria**
- A3.1 Inheritance schemes: Weismannian, fission and Lamarckian compared; default chosen
- A3.2 Mutation operators and evolvable mutation rate: at least one operator gives sustained gains
- A3.3 Quality-diversity versus fitness-only selection: the archive preserves niches and recovers faster
- A3.4 Horizontal transfer: useful rules spread faster without harmful ones spreading unchecked

## Phase 4: Colonies

**Models.** The default cell at the time. A4.3 and A4.4 cross-verify over text until B7 passes; latent alignment then becomes the default consensus substrate, with text as the comparison.

**Deliverables**
- Cell-to-cell messaging: local transport first, then Celluler over Pear/Holepunch
- Signal actions and morphogen-style broadcasts; shared colony energy
- Expression programs selected by signals; lateral inhibition
- Consensus by cross-verification: a relation proposed by one cell is adopted only if it lowers surprise on other cells' own observations; majority voting is implemented only as a negative control

**Environments**
- Multi-resource dish: two resource types that need different senses
- Colony dish with adhesion and neighbor signaling

- Partial-view dish: cells observe different parts of the same environment

**Exit criteria**
- A4.1 Division of labor: differentiating colonies develop stable types and beat generalists
- A4.2 Lateral inhibition: type ratios move closer to the optimum
- A4.3 Consensus as a shared interface: cross-verified consensus beats naive merging, no sharing and majority voting (negative control)
- A4.4 Vocabulary construction: colonies that negotiate their message vocabulary converge on a compact shared one, with shorter messages than a fixed natural-language vocabulary at equal task success. Builds on A1.9 and A4.3

## Phase 5: Development and growth control

**Models.** The default cell at the time.

**Deliverables**
- Developmental program: one founder cell grows into a colony
- Target-composition homeostasis, gated division, apoptosis
- Defector (cheater) detection and resistance

**Environments**
- Development dish with damage events (random and type-targeted removal of 30% of cells)
- Defector insertion into healthy colonies
- Multi-colony competition with colony-level selection

**Exit criteria**
- A5.1 Development from one founder cell: colonies reach and hold a target composition
- A5.2 Regeneration: with a setpoint, colonies recover after losing 30% of cells
- A5.3 Cheater resistance: at least one control mechanism contains defectors
- A5.4 Germ-line emergence: whether a reproductive type emerges, or must be designed in

## Phase 6: Substrates

Weight consolidation (A6.1, A6.2) can start once A2.3 sleep consolidation and A2.6 verified consolidation work, in parallel with Phases 3–5. Because A2.6 tests the key design choice, A6.1 and A6.2 are framed as confirmations at full scale rather than open exploration.

Defaults adopted (following Buehler 2026): a shared trunk plus personal per-cell adapters, unconstrained LoRA (orthogonal constraints gave no gain there), and replay to protect earlier knowledge.

**Models.** A6.1 and A6.2 confirm A2.6, which is defined on a language-model base. Whether the same consolidation is also run as adapters on Track B's world model ([latent-pmda.md](latent-pmda.md), Learning clocks) depends on B3 and B4.

**Deliverables**
- Per-cell LoRA adapters trained during sleep, from long-confirmed relations and from high-surprise transitions
- Per-type adapters and multi-adapter serving
- Multimodal models for sensory cell types
- Trained encoders and decoders for stages, distilled from logged traces

**Environments**
- Multisensory dish: one resource visible only in images, another only in sound

**Exit criteria**
- A6.1 Graph-to-weights consolidation (confirmation, gated on A2.6): ΔS of consolidated relations falls to about zero; removing them leaves excess bits unchanged
- A6.2 Adapters learned from surprising transitions (confirmation, gated on A2.6): beats graph-only learning without more forgetting than A1.6
- A6.3 Per-type adapters for specialized cells: improve fitness at modest cost
- A6.4 Multimodal sensory cells: fitness gain justifies the latency cost
- A6.5 Trained encoders and decoders per stage: match general-model learning at a fraction of the latency

Track B covers A6.4 (B1) and A6.5 (B2, B5) earlier; when those gates pass, the Phase 6 versions become confirmations at full scale, and the multisensory dish is built when B1 starts.

## Related evidence

- Buehler, *By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science* (alphaXiv, Dec 2026), https://www.alphaxiv.org/abs/2611.shared-representations-scientific-discovery. A frozen base model with LoRA updates from simulator-verified labels improves sharply on held-out cases while an unverified self-loop does not; swarms with a shared trunk, personal adapters and a shared board scale to 256 agents; unverified majority voting fails when a misconception is shared. This informs A2.6, A4.3 and the Phase 6 defaults. Caveats: swarm results are single-seed, all environments are deterministic simulators, and the paper is not peer reviewed. In Amoeba the verifier is the world's next observation, which is noisy, hence the reliance on excess bits.
- Balestriero & LeCun, *LeJEPA* (arXiv:2511.08544) and *Proving and Improving the Platonic Representation Hypothesis with JEPAs* (arXiv:2610.39302, Oct 2026); Klindt, LeCun & Balestriero, *When Does LeJEPA Learn a World Model?* (arXiv:2605.26379). These motivate Track B. Caveats and rebuttals are listed in [custom-models-track.md](custom-models-track.md).
