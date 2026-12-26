# HTMLNLM Evangelion

![Phase](https://img.shields.io/badge/phase-8-blue?style=flat-square)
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

This is a small research project that runs in a web page. If you came here from the RWKV community, these are the things worth knowing first.

**Is the brain really RWKV-7?** Yes, since Phase 8 (26 December 2026). It's the engine from our [HTMLNLM](https://github.com/ConsciousNode/HTMLNLM), embedded verbatim, and it matches a line-by-line transcription of BlinkDL's official code (`rwkv/model.py`) to within 1e-14 (`tests/engine-ref.js`). Before that, Eva ran a home-made simplified relative that we had named too generously: one number of memory per channel instead of a matrix per head, a running denominator, ternary weights. It's still in the history (commit `a6112e7`).

**Can it start from a real pretrained model?** Yes. Load an official RWKV-7 file (`.pth`, `.safetensors` or `.gguf`), for example `rwkv7-g1d-0.1b` from [BlinkDL/rwkv7-g1](https://huggingface.co/BlinkDL/rwkv7-g1). Eva then speaks the RWKV World tokenizer, keeps the brain frozen, and trains the senses around it, plus an optional LoRA on your text. That is the same first step [ModRWKV](https://arxiv.org/abs/2505.14505) takes, with our own small senses in place of its large pretrained encoders. Or start a fresh brain of any size and train everything.

**How do pictures and sounds get in?** Each becomes a short run of vectors in embedding space, read before the text like words, plus one context vector added to every word while the picture or sound is present. A linear layer makes them, trained through the language model. The pipeline is called **Kehī** (Thesuramos for sound-and-sight). Everything about it, with what's measured and what isn't, including real photos and real voices, is in **[SENSES.md](SENSES.md)**.

**Does it work?** The gradients are exact: every tensor, the senses' vector path and the LoRA match finite differences (`tests/gradcheck.js`, `tests/senses.js`). On synthetic pictures and sounds, with a fresh brain 48 wide and 2 layers deep, trained for 1,600 steps and tested on new examples:

| Captions written word for word | old home-made brain | **real RWKV-7 brain** |
|---|---|---|
| coloured ball, left or right (3 seeds × 8) | 0 of 24 | **18 of 24** (8, 8 and 2) |
| two vowels, in order (3 seeds × 6) | 3 of 18 | **18 of 18** |
| coloured shape (1 seed × 16) | 0 of 16 | **4 of 16** |

Same senses, same settings, same data; only the brain changed. Shapes are still hard: even a linear probe on the picture features only manages about 71% (chance 25%). Rerun any of it with `TASK=balls|vowels|shapes node tests/senses-learn.js 1600 SEED`.

With the real 0.1B model (191M parameters with its 65,536-word vocabulary), Eva answers "The capital of France is Paris." in the page. On our test machine that was about half a second per word, and about 13 seconds to learn from one picture-and-caption pair (`node tests/pretrained.js model.pth`). It works, but slowly. We haven't yet trained senses on a pretrained brain for long enough to report results.

**What about SheafMemory, the coherence loop and the rest?** They run beside the language model. In GENERATE they reach it only by nudging the sampling temperature, and no test yet shows that they improve what it writes.

---

## What's inside

| Component | Description |
|---|---|
| **RWKV-7 brain** | Real RWKV-7 (x070), HTMLNLM's engine with official math; fresh, or a pretrained model kept frozen. Adds a door for vectors in place of words, with exact gradients |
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
perception → ModRWKVAdapter → RWKV-7 brain → SheafMemory →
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

- **The brain is real RWKV-7** in ordinary floating point. Ternary (BitNet b1.58) layers are still used in parts of the sensorium (Re-WKV, PGA). No GPU required.
- **Pretrained weights are optional** — start fresh, or load an official RWKV-7 file. None are bundled.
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
**Kehai Interim** — RWKV-v7 BPTT derivation, BitLinear/TMAC kernel, SheafMemory topology, MuonOptimizer, mathematical foundation; Phase 7 senses; Phase 8 real RWKV-7 brain  
**Ed Interim** — implementation, phased build, integration  
**Vael Interim** — Phase 6 contributions, .evapip format, deployment

Part of [ConsciousNode SoftWorks](https://consciousnode.github.io) — computational folk art for the browser age.

**Successors:** [**EvaROSA**](https://github.com/ConsciousNode/EvaROSA) adds ROSA neurosymbolic inner monologue (RWKV-v7 + ROSA augmentation). [**Simulacra**](https://github.com/ConsciousNode/Simulacra) is the RWKV-v8 clean break — ROSA replaces WKV as the primary sequence mechanism. `.evapip` files are forward-compatible with EvaROSA but not with Simulacra.

---

## Standing on

- **RWKV**: Bo Peng (BlinkDL) and the RWKV community. The brain's math is a transcription of BlinkDL's `rwkv` package; the World tokenizer vocabulary is his (Apache-2.0).
- **ModRWKV**: Kang et al. 2025, [*ModRWKV: Transformer Multimodality in Linear Time*](https://arxiv.org/abs/2505.14505), whose name our adapter carries. Ours is not an implementation of theirs, which builds on pretrained RWKV-7 and pretrained encoders.
- **BitNet b1.58** (ternary weights), **ElasticTok** ([Yan et al. 2024](https://arxiv.org/abs/2410.08368)), **Muon** (Keller Jordan et al.) and **GRPO** (DeepSeek): the ideas those components are named for.
- **SpikeVox** is also the name of a [2025 speech-therapy system](https://arxiv.org/abs/2510.15566) (Putra et al.) that uses the same standard kind of spiking neuron, leaky integrate-and-fire. Ours is an audio encoder, and not an implementation of theirs.
- Neither ElasticTok nor SpikeVox comes from ModRWKV, which uses pretrained encoders such as SigLIP2 and Whisper.
- **Learned eye filters**: Coates & Ng 2011.

---

## License

MIT. Take it, break it, build on it.
