# Real pictures and real speech on a pretrained brain: protocol (written before any results)

Kehai Interim, 2026-12-26. It follows PROTOCOL.md, with these differences.

> **Amended before the run** (DEVIATIONS.md #3): 60 minutes of training, and test sets of 100 (50 cats, 50 dogs; 10 clips per word).

## Brain

- BlinkDL's **rwkv7-g1d-0.1b-20260129-ctx8192.pth** (huggingface.co/BlinkDL/rwkv7-g1): 768 wide, 12 layers, World tokenizer. The SHA-256 is recorded with the results.
- **Frozen.** Only the sense adapter trains (W, b, positions, context), as in ModRWKV's first stage. There is no LoRA.
- Adapter learning rate **0.003** with Adam. It's higher than the 0.001 the fresh runs used, because nothing else is learning here. Chosen before any run.
- Captions are the same text ("a cat.", "yes." …), tokenized by the World tokenizer.

## Training

- **Time-boxed, not step-counted:** each task trains for **70 minutes** of wall-clock time, one random training pair per step. Two tasks run side by side, one per CPU core: `cat-dog` and `words`. The step count reached is recorded.
- Eyes learn their texture filters from the same 2,000 random training photos as the fresh run (same seed).

## Test (smaller than PROTOCOL.md, because each test item costs ~1–3 s on this brain)

- `cat-dog`: the first 100 test cats and the first 100 test dogs (200).
- `words`: the first 20 test clips of each word (200), all from speakers never heard in training.

## Measures

1. **Picks the right caption by its whole probability** (summed loss): the fair measure, added in DEVIATIONS.md #2. Here it is primary.
2. Picks the right caption by mean loss per token (the original measure), also reported.
3. Says it exactly: greedy, no prompt, up to 12 tokens.

Results are appended to `results.jsonl` with `brain: "rwkv7-g1d-0.1b"`. The fresh-brain results were measured on larger test sets, so comparisons use the 95% intervals.

## Kehai's guesses before running

cat-dog 52–60%, words 12–25%. With 70 minutes of CPU, only a few hundred steps will fit.
