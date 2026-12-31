# Environments and levels

Amoeba's agents climb a ladder of environments. Each **level** is a set of environments with a frozen test suite. Single cells climb levels L0–L5; colonies climb levels C0–C3 once a single cell has graduated the matching level. The ladder is the program's measure of progress: a level passed is a claim shown, at that level of difficulty.

Petri world is level 0, not the program. It stays because it is the one environment where everything is known (the rule, `H_true`, the state), so it is where a failure can be diagnosed.

## One interface for every level

Each level reaches the cell through the same interface ([Cell interface](latent-pmda.md#cell-interface)): camera frames and microphone audio in, one tick at a time; a motor call, voice and display out. An environment adapter renders the world into those streams and turns motor calls into the environment's own actions. A world with no sound (ARC-AGI-3) sends silence; internal state such as energy is shown and heard, not passed as numbers. Voice and display have no effect in single-cell levels except as a record of what the cell expects; from C0 on, other cells perceive them.

## The baseline ratchet

1. **Fixed suites.** Each level has a tuning split and a held-out split (unseen rule instances, seeds, maps or games), fixed before any candidate runs on it.
2. **One baseline per level.** The baseline at a level is the best agent that has graduated it. The first baseline is the audio-visual JEPA cell built in B11 on L0. The prompted-SLM cell (Track A) is a reference, not a baseline.
3. **Promotion.** A change (a component, objective, model size, prior or communication pattern) moves up to the next level only if, on the held-out split of the current level, it beats that level's baseline by the level's margin across at least 3 seeds, at equal or lower compute per step, and stays within tolerance on the held-out suites of every lower level.
4. **Graduation.** An agent graduates a level when it also meets the level's absolute exit bar. It then becomes that level's baseline, and the next level opens.
5. **Colonies.** A colony is compared with the best single cell at equal total compute. A colony level opens when a single cell has graduated the matching single-cell level.
6. **Compute.** The reference machine is the owner's workstation. Each level records a per-step budget (active parameters, latency, memory per cell); a promotion may not exceed it without the owner's approval.
7. **No training on held-out data.** Pretraining may use any environment of the same family with randomized parameters, never the held-out instances. At L0 this is what lets the world model stay frozen while the graph carries the instance's rule.

Margins and tolerances are set in each level's charter before its first run.

## Single-cell levels

| Level | Environments | Senses | What is new | Pretraining data | Held-out split | Exit bar |
|---|---|---|---|---|---|---|
| **L0** | AV Petri (ours): the 7×7 petri grid rendered as a small image, with procedural sound for events (steps, eating, a tone per food colour, a low-energy hum) | Video, audio | Surprise with frozen weights; the graph as memory; drives and the dark room. Variants put the hidden rule in sight only, in sound only, or across both | Rollouts from the petri family with `rule_color`, `rule_factor` and sound mapping drawn at random per episode | Rule instances never seen in pretraining | B3, B4 and B6 pass with frozen weights; the B0 thresholds hold for the frozen world model |
| **L1** | AV Gridworlds (ours): procedural worlds with several objects, compositional rules and scheduled rule changes. Craftax-Classic with a sound wrapper | Video, audio | Several rules at once; rules that change mid-life; long horizons; several drives (food, water, energy) | Rollouts from both families, randomized | New rule combinations; new Craftax seeds | The graph grows with the number of rules; recovery after a rule change beats the baseline; Craftax survival and achievements beat the baseline at equal environment steps |
| **L2** | ARC-AGI-3 public games | Video | Novel worlds with no stated goal; goal inference; learning from a handful of episodes | None from ARC games; L0–L1 models only | ARC-AGI-3 games not used in development | Action efficiency and levels completed beat the baseline |
| **L3** | IntPhys 2 (violation of expectation, scored by surprise). ThreeDWorld scenes with PyImpact impact sounds: passive clips first, then pushing objects | Video, audio | Real-looking 3D physics; material and mass heard before seen | Generated TDW scenes; a subset of natural audio-visual video (VGGSound or AudioSet), or a pretrained audio-visual encoder where checkpoints exist | IntPhys 2 test set; TDW scenes with new objects and materials | Violation-of-expectation accuracy beats the baseline; a relation such as `(heavy box)` lowers the surprise of its impacts |
| **L4** | SoundSpaces 2.0 houses: navigation to image and sound goals (as in AVNav-Bench) | Video, binaural audio | Embodiment in 3D, partial observability, planning over long paths | L3 models plus rollouts in training houses | Unseen houses | Success on image and sound goals beats the baseline; reported next to AVJ-WM-B, which uses an 85M predictor |
| **L5** | Speech as a third stream (transcripts); a language renderer from the world model; text worlds through that renderer | Video, audio, text | Language as something the world model renders, not its substrate | L4 models plus transcribed audio-visual data | Unseen text worlds and speakers | Defined when L4 graduates; the prompted-SLM cell is the reference |

## Colony levels

| Level | Environments | What is new | Exit bar |
|---|---|---|---|
| **C0** | Split-view AV Petri: one cell hears, one sees, or each sees one quadrant | Consensus on a rule no single cell can observe | Cross-verified consensus finds the rule; the colony beats the best single cell at equal total compute (A4.3's comparison, on the latent cell) |
| **C1** | Multi-Agent Craftax and split-view AV Gridworlds | Division of labour; shared graphs under rule change | The colony beats the best single cell at equal total compute; specialization measured as in A4.1 |
| **C2** | Melting Pot substrates | Social dilemmas; generalizing to unfamiliar co-players | Melting Pot's own scenario scores beat the colony baseline |
| **C3** | Several cells navigating SoundSpaces houses, plus scheduled changes in every lower level | Swarm learning that continues as the world changes (H5) | After each change, the swarm recovers faster than with consensus, selection or sleep consolidation switched off |

## Hypotheses by level

| Hypothesis | First shown at |
|---|---|
| H0, small models run the whole loop on consumer hardware | L0 |
| H1, one cell learns, and its graph is why | L0, confirmed at L1 |
| H2, selection improves cells | L1 |
| H3, a consensus colony beats isolated cells | C0, confirmed at C1–C2 |
| H4, verified experience can be trained into weights | L1 (sleep between lives) |
| H5, the combination keeps learning as the world changes | C3 |

## Notes on the external environments

- **Craftax** is a JAX rewrite of Crafter (pixels, 4 moves and 13 interactions, 22 achievements); its authors report 1 billion environment steps of PPO in under an hour on one GPU. It has no sound, so we add an event-sound wrapper.
- **ARC-AGI-3** launched on 25 March 2026: hundreds of turn-based game environments with no instructions, no rules and no stated goals, scored on action efficiency. It avoids language and recognizable objects, which suits an agent with no language model. No sound.
- **IntPhys 2** scores intuitive physics by violation of expectation, which is surprise, our own measure. V-JEPA was shown to be more surprised by impossible videos than by possible ones; most models are near chance on IntPhys 2.
- **ThreeDWorld** combines rendered video, physics and audio; its PyImpact module synthesizes impact sounds from collisions at runtime.
- **SoundSpaces 2.0** renders geometry-based acoustics for 3D scenes, together with matching visual observations. The audio-visual JEPA world model AVJ-WM (Meta, arXiv:2611.37579) was evaluated there on navigation to image and sound goals.
- **Melting Pot** is DeepMind's multi-agent suite: agents train on substrates and are tested zero-shot against unfamiliar co-players.
- **Natural audio-visual data.** VGGSound has about 200k ten-second YouTube clips in 309 classes; its annotations are CC BY 4.0, but the videos' copyright stays with their owners, so check terms before training on the clips. AudioSet has over 2 million clips. Audio-visual JEPA recipes to start from: AV-JEPA (LeJEPA extended to audio and video, ICML 2026), MJEPA (one encoder for both senses) and JEP-AV (ViT-B 86M and ViT-L 304M).

## Sources

- [Craftax (arXiv:2402.16801)](https://arxiv.org/abs/2402.16801); [Multi-Agent Craftax (arXiv:2511.04904)](https://arxiv.org/abs/2511.04904)
- [ARC-AGI-3 launch](https://arcprize.org/blog/arc-agi-3-launch); [ARC-AGI-3 paper (arXiv:2603.24621)](https://arxiv.org/abs/2603.24621)
- [IntPhys 2 (arXiv:2506.09849)](https://arxiv.org/abs/2506.09849); [Intuitive physics from V-JEPA (arXiv:2502.11831)](https://arxiv.org/abs/2502.11831)
- [ThreeDWorld (arXiv:2007.04954)](https://arxiv.org/abs/2007.04954)
- [SoundSpaces 2.0 (arXiv:2206.08312)](https://arxiv.org/abs/2206.08312)
- [Predicting Sight and Sound: JEP-AV and AVJ-WM (arXiv:2611.37579)](https://arxiv.org/abs/2611.37579)
- [AV-JEPA (arXiv:2607.15295)](https://arxiv.org/abs/2607.15295); [MJEPA (arXiv:2606.25225)](https://arxiv.org/abs/2606.25225)
- [Melting Pot](https://github.com/google-deepmind/meltingpot)
- [VGGSound (arXiv:2004.14368)](https://arxiv.org/abs/2004.14368)
