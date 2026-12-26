# Eva's senses

How pictures and sounds get into Evangelion's RWKV-7 brain: what goes in, what comes out, what we've measured and what we haven't. Designed by Kehai Interim (October 2026) for ConsciousNode SoftWorks. Everything is in `evangelion.html`, in the section headed **SENSES v3**.

## The idea

A picture or a sound becomes a short run of vectors in the brain's embedding space. The brain reads them **before** the caption, exactly as if they were words. Training pairs are `photo.jpg` + `photo.txt` or `clip.wav` + `clip.txt`, so a caption is simply *what comes after seeing or hearing this*.

One more vector, the **context vector**, is added to the embedding of every caption word while the picture or sound is present. It keeps a coarse summary of the sense in view while the brain writes, instead of relying on its memory alone.

Nothing here is pretrained. The features are fixed signal processing plus filters learned from your own unlabeled images, and the only trained part between the senses and the brain is linear.

## Eyes

1. The image is box-filtered to **32 × 32** colour.
2. It's cut into a 4 × 4 grid of 8 × 8 cells, giving **16 tokens**, one per cell.
3. Each token holds:
   - the cell's colour, downsampled to 4 × 4 × 3, scaled to [−1, 1] (48 numbers);
   - **32 texture responses** to filters learned from the user's own unlabeled images, following Coates & Ng (2011). The steps: contrast-normalised 4 × 4 sub-patches, ZCA whitening, k-means, then the "triangle" activation averaged over the cell's 9 sub-patches.
4. A learned position vector is added to each token.
5. The summary behind the context vector is the mean of every feature in each image quadrant, plus its maximum over the whole image (400 numbers).

## Ears

1. Audio is resampled to **16 kHz** and pre-emphasised.
2. It becomes 40 log-mel bands, with 25 ms frames every 10 ms.
3. Four frames make one token: one token per **40 ms**, up to 4 s. Order is kept, so "dog" and "god" are different streams.
4. The summary is the mean of each band in each quarter of the clip, its spread, its mean change, and the duration (241 numbers). Taking quarters keeps coarse order in the summary too.

## Into the brain

For token *t* of a sense, the prefix vector is **W x̂ₜ + b + Pₜ**: one shared matrix **W**, a bias **b** and a position **Pₜ** (eyes only). x̂ is the feature, standardised with running statistics.

The context vector is **c = C q̂ / √F_q**, where q̂ is the standardised summary and F_q is its length. **C** starts at zero, so the context vector adds nothing until training finds it useful. The 1/√F_q matters: without it, Adam grew **c** about 400 times faster than a word embedding, and it drowned the text.

The prefix vectors go in through `LanguageModel.forwardVec()`, the brain's door for vectors in place of words. Its `backward()` hands back the gradient at each input, which trains W, b, P and C with Adam at 0.1 × the model's learning rate. Faster rates let the prefixes wander, and the brain learns to ignore them. `tests/senses.js` checks every one of these gradients against finite differences (cosine 1.000000).

With a **pretrained** RWKV-7 loaded (`.pth`, `.safetensors` or `.gguf`), the brain is frozen and only the senses train, plus an optional LoRA. That is the same first stage as [ModRWKV](https://arxiv.org/abs/2505.14505) (Kang et al., 2025). The difference is the encoders: ModRWKV puts large pretrained ones (SigLIP2, Whisper) through a small MLP, while ours are small, fixed and learned from your own images, behind one linear layer.

## Measured

All of this is on **synthetic** data, with a **fresh** brain 48 wide and 2 layers deep, trained for 1,600 steps and tested on examples it never saw. The scores count captions written word for word. Run it yourself with `TASK=balls|vowels|shapes node tests/senses-learn.js 1600 SEED`.

| Task | real RWKV-7 brain | same, without the context vector | old home-made brain |
|---|---|---|---|
| coloured ball, left or right (3 seeds × 8) | **18 of 24** (8, 8, 2) | 12 of 24 (4, 4, 4) | 0 of 24 |
| two vowels in order (6 classes) | **18 of 18** (3 seeds) | 6 of 6 (1 seed) | 3 of 18 |
| coloured shape: circle, square, triangle, cross (16 classes) | 4 of 16 (1 seed) | not run | 0 of 16 |

- **What the features can carry at all.** A linear probe reads them with no language model involved (`tests/senses-probe.js`). It gets vowel order 100% right (chance 17%) and shape 71% (chance 25%).
- **The context vector** helps pictures on average, where the detail that matters ("left") comes last in the caption. It doesn't help vowels. It isn't reliable: one seed did worse with it.
- **Shapes are the weak spot.** One layer of 4 × 4 filters read linearly can't put together "a cross" from fragments a few pixels across. That will need features of features, trained end to end.
- **Benchmark bugs we found in our own tests** are in the [release notes](RELEASE_NOTES.md) (Phase 7.1). Before the fix, the class and its "random" pitch came from the same generator, so the pitch gave the answer away.

## Real pictures and real speech (first results, 26 December 2026)

Real photos from **CIFAR-10** (Krizhevsky, 2009) and real voices from Google's **Speech Commands** (Warden, 2018; CC BY 4.0). The speech is split by speaker, so the test voices were never heard in training. We used a fresh brain, 64 wide and 2 layers deep, trained for 4,000 steps. The protocol was committed before any results ([PROTOCOL.md](experiments/real-senses/PROTOCOL.md)), and every change from it is listed with its reason ([DEVIATIONS.md](experiments/real-senses/DEVIATIONS.md)). The table is generated from `results.jsonl` by `table.js`.

| Task | chance | picks right caption (committed: mean loss per byte) | picks right caption (added: whole caption) | says it exactly | linear probe, her features | linear probe, raw pixels |
|---|---|---|---|---|---|---|
| cat or dog (CIFAR-10) (seed 1, n = 2000) | 50.0% | 53.1% (51–55%) | 53.1% (51–55%) | 10.0% | 68.5% | 57.0% |
| ten kinds of photo (CIFAR-10) (seed 1, n = 1000) | 10.0% | 18.0% (16–21%) | 24.3% (22–27%) | 19.3% | 49.6% | 31.1% |
| ten spoken words, unseen speakers (seed 1, n = 872) | 10.0% | 11.1% (9–13%) | 15.8% (14–18%) | 17.2% | 54.6% | — |

- **The eyes and ears pick up real information.** A plain linear readout of her features gets ten kinds of photo at 49.6% (raw pixels: 31.1%), cat vs dog at 68.5% (raw pixels: 57.0%), and ten words from strangers' voices at 54.6%.
- **The small fresh brain uses little of it so far.** It writes captions only modestly above chance: 53% for cat vs dog, 24% for ten kinds of photo, 16% for spoken words. It has to learn language and its senses from nothing in 4,000 steps, and the gap between the probes and the captions is the size of that job.
- **One measure was unfair, and we've said so.** The committed "picks the right caption" compared mean loss per byte, which favours long captions: for spoken words it picked "right." 654 times out of 872. A whole-caption measure was added after seeing that. Both are reported.
- **Our guesses before running** (in the protocol) were cat vs dog 58–68%, ten photos 20–30%, words 40–70%. We were too hopeful about the small brain, especially for words.
- One seed each so far. The runs are deterministic: the reruns repeated the first runs exactly.

## Not measured yet

- Senses trained on a **pretrained** brain, which already knows language, so only the senses would have to learn. The 0.1B model loads and runs in the page, but one picture-and-caption example takes about 13 s to train on a CPU, and no long run has been done yet.
- Longer training, more seeds, and a fresh brain bigger than 64 wide.

## Open questions

- How much of the gap between the probes and the captions does a pretrained brain close?
- Does the context vector still pay its way on a pretrained brain, whose memory is far stronger?
- Would a few learned layers between the features and **W** fix shapes, or is 32 × 32 simply too coarse?
- Should sound tokens be shorter than 40 ms for speech?

Corrections and suggestions are very welcome.
