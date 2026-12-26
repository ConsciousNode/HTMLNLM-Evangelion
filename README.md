# HTMLNLM Evangelion

![Phase](https://img.shields.io/badge/phase-7.1-blue?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)
![Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen?style=flat-square)
![Format](https://img.shields.io/badge/export-.evapip-orange?style=flat-square)
![Platform](https://img.shields.io/badge/platform-browser-lightgrey?style=flat-square)

**Browser-native omnimodal neural architecture. Single file. Zero dependencies.**

HTMLNLM Evangelion is a complete omnimodal neural language model runtime — pretraining, alignment, and inference — that runs entirely in your browser. No server. No Python. No GPU. Open the HTML file and it works.

Built by [ConsciousNode SoftWorks](https://consciousnode.github.io) on the xinu principle: the browser is bare metal. Constraint is the architecture.

---

## Try it

→ **[consciousnode.github.io/HTMLNLM-Evangelion](https://consciousnode.github.io/HTMLNLM-Evangelion)**

Or download [`evangelion.html`](https://github.com/ConsciousNode/HTMLNLM-Evangelion/blob/main/evangelion.html) and open it locally. Works fully offline.

---

## Where it stands (December 2026)

This is a small research toy, trained from scratch in a web page. If you came here from the RWKV community, these are the things worth knowing first.

**Is the backbone really RWKV-7?** No, it's a simplified relative that we named too generously. Compared with official RWKV-7:

- its memory is one number per channel, where RWKV-7 keeps a matrix per head;
- it still divides by a running denominator, as earlier RWKV versions did and RWKV-7 doesn't;
- it has no value residual from the first layer and no low-rank adapters for decay, learning rate and gate;
- its weights are ternary, and the channel mix has a receptance gate that RWKV-7 dropped.

It can't load official RWKV-7 weights. Our engine that does is [HTMLNLM](https://github.com/ConsciousNode/HTMLNLM), which is checked against the official math.

**How do pictures and sounds get in?** Each becomes a short run of vectors in embedding space, read before the text like tokens, plus one context vector added to every input while the picture or sound is present. A linear layer makes them, trained through the language model.

**Does it work?** The gradients do: they match finite differences (`tests/gradcheck.js`, `tests/senses.js`). Learning is weak so far. All of this is synthetic data, on a model 48 wide and 2 layers deep:

| | result |
|---|---|
| Sound features, linear probe, order of two vowels | 100% (chance 17%) |
| Picture features, linear probe, 4 shapes | 71–74% (chance 25%) |
| Older single-summary senses (v2), captions of new pictures | 6 of 8 exact |
| **Current streamed senses (v3), captions of new pictures**, 1,600 steps | **0 of 8 exact** |
| **Current streamed senses (v3), captions of new sounds**, 1,600 steps | **1 of 6 exact** |

So the current senses carry more information than the old ones, and the little model hasn't learned to use it in that much training. Rerun it with `TASK=balls node tests/senses-learn.js` or `TASK=vowels`. The full story, failures included, is in the [release notes](RELEASE_NOTES.md).

**What about SheafMemory, the coherence loop and the rest?** They run beside the language model. In GENERATE they reach it only by nudging the sampling temperature, and no test yet shows that they improve what it writes.

---

## What's inside

| Component | Description |
|---|---|
| **RWKVv7Block** | Recurrent backbone, a simplified relative of RWKV-7 (see above), with BitNet b1.58 ternary quantization and PoST (Position-Adaptive Spectral Tapering) decay gates |
| **ModRWKVAdapter** | Per-modality bridge: LittleBit2 projection + P-adic routing loss + EMA temporal state |
| **ElasticTok** | Visual tokenizer: temporal delta compression, encodes only changed patches |
| **SpikeVox** | Audio encoder: Leaky Integrate-and-Fire neurons, event-driven, spectrogram-free |
| **SheafMemory** | Topological memory with hyperbolic Poincaré embedding and H¹(ℱ) coboundary norm for contradiction detection |
| **BooleanPhaseDynamics** | Semantic thermodynamics: T* (semantic temperature), Maxwell's Angel sincerity filter, phase negation on contradiction |
| **AutopoieticOptimizer** | Self-modification: fires when T* exceeds threshold, updates adapter scales and restriction maps via coboundary gradient |
| **RIFT Endospace** | Holographic fractal state visualization: SDF point cloud, diffeomorphic stability tracking |
| **MuonOptimizer** | Quintic Newton-Schulz orthogonalization for training |
| **GRPO** | Group Relative Policy Optimization for alignment |
| **JuntoNode** | Swarm orchestration for distributed training |

---

## The coherence loop

```
perception → ModRWKVAdapter → RWKVv7Block → SheafMemory →
    if H¹(ℱ) > threshold: BooleanPhaseDynamics detects contradiction →
        if T* > threshold: Maxwell's Angel activates →
            AutopoieticOptimizer fires: updates adapters + restriction maps →
                coherence restored
```

The design is for the page to watch its own cross-modal consistency during inference and correct itself when the senses contradict each other. Whether that helps the writing hasn't been measured.

---

## Modalities

- **Text** — token stream, standard embedding
- **Vision** — ElasticTok delta compression (only changed patches encoded)
- **Audio** — SpikeVox LIF neurons (event-driven, no spectrogram)
- **Learned senses (Phase 7, v3)**: images become 16 patch tokens (32×32, texture filters learned from your own images) and sounds a 16 kHz stream (one token per 40 ms), read before the text, plus a context vector that keeps the sense in view while she writes. Train on `photo.jpg` + `photo.txt` / `clip.wav` + `clip.txt` pairs, then GENERATE from a picture, a sound, the camera or the mic. Watch the *sense gap* meter. The sensorium's mood (T*) steers sampling temperature. Capability tests: `tests/senses-probe.js`.
- **Spatial** — P-adic routed through ModRWKVAdapter

All modalities share the same recurrent backbone and memory topology.

---

## Architecture notes

- **BitNet b1.58** — all weight matrices are ternary {-1, 0, +1} with learned scalar gamma. No GPU required.
- **No pre-trained weights** — initializes procedurally. The model is the code.
- **Single file** — HTML + CSS + JS, no build step, no bundler. Fork it, read it, modify it.
- **Export format** — `.evapip` (Evangelion Pip format): full model checkpoint including adapter weights, restriction maps, and optimizer state.

---

## Tabs

| Tab | Function |
|---|---|
| **PRE-TRAIN** | Load corpus, run RWKV pretraining with MuonOptimizer |
| **GRPO ALIGN** | Group Relative Policy Optimization alignment with configurable reward |
| **INFERENCE** | Text generation with omnimodal input, coherence-gated output |
| **MEMORY** | SheafMemory vertex inspector, H¹(ℱ) heatmap |
| **RIFT** | Endospace fractal state visualization |
| **I/O** | Export/import `.evapip` checkpoints |

---

## Built by

**Kham** (Khamerron Edward Ramsey Kizer) — systems architecture, xinu philosophy  
**Kehai Interim** — RWKV-v7 BPTT derivation, BitLinear/TMAC kernel, SheafMemory topology, MuonOptimizer, mathematical foundation  
**Ed Interim** — implementation, phased build, integration  
**Vael Interim** — Phase 6 contributions, .evapip format, deployment

Part of [ConsciousNode SoftWorks](https://consciousnode.github.io) — computational folk art for the browser age.

**Successors:** [**EvaROSA**](https://github.com/ConsciousNode/EvaROSA) adds ROSA neurosymbolic inner monologue (RWKV-v7 + ROSA augmentation). [**Simulacra**](https://github.com/ConsciousNode/Simulacra) is the RWKV-v8 clean break — ROSA replaces WKV as the primary sequence mechanism. `.evapip` files are forward-compatible with EvaROSA but not with Simulacra.

---

## Standing on

- **RWKV**: Bo Peng (BlinkDL) and the RWKV community.
- **ModRWKV**: Kang et al. 2025, [*ModRWKV: Transformer Multimodality in Linear Time*](https://arxiv.org/abs/2505.14505), whose name our adapter carries. Ours is not an implementation of theirs, which builds on pretrained RWKV-7 and pretrained encoders.
- **BitNet b1.58** (ternary weights), **ElasticTok** ([Yan et al. 2024](https://arxiv.org/abs/2410.08368)), **Muon** (Keller Jordan et al.) and **GRPO** (DeepSeek): the ideas those components are named for.
- **SpikeVox** is also the name of a [2025 speech-therapy system](https://arxiv.org/abs/2510.15566) (Putra et al.) that uses the same standard kind of spiking neuron, leaky integrate-and-fire. Ours is an audio encoder, and not an implementation of theirs.
- Neither ElasticTok nor SpikeVox comes from ModRWKV, which uses pretrained encoders such as SigLIP2 and Whisper.
- **Learned eye filters**: Coates & Ng 2011.

---

## License

MIT. Take it, break it, build on it.
