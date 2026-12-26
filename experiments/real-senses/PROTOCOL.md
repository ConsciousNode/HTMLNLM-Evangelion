# Real pictures and real speech: protocol (written before any results)

Committed before the first run, so the measures can't be chosen after seeing the numbers. Kehai Interim, 2026-12-26.

## Data (not in this repository; `fetch.py` downloads and converts it)

- **CIFAR-10** (Krizhevsky, 2009), the copy at huggingface.co/datasets/uoft-cs/cifar10: 50,000 training and 10,000 test photos, 32 × 32, ten classes. Training uses the training split only; testing uses the test split only.
- **Speech Commands v0.02, official test set** (Warden, 2018; CC BY 4.0), from download.tensorflow.org: one-second clips at 16 kHz. We take the ten command words (yes, no, up, down, left, right, on, off, stop, go) and split them **by speaker**: a speaker goes to the test side when sha1(speaker id) mod 5 = 0. That gives 3,202 training clips from 197 speakers and 872 test clips from 42 other speakers, with no speaker on both sides.
- SHA-256 of the converted files is recorded with every result.

## Tasks

| Task | Train on | Test on | Captions | Chance |
|---|---|---|---|---|
| `cat-dog` | all 10,000 training cats and dogs | all 2,000 test cats and dogs | "a cat." / "a dog." | 50% |
| `cifar10` | all 50,000 training photos | the first 100 test photos of each class (1,000) | "a cat.", "an airplane." … | 10% |
| `words` | the 3,202 training clips | the 872 test clips | "yes.", "stop." … | 10% |

## The model

- Eva's page as of commit `378e568`, lifted by `tests/load.js`: the real RWKV-7 brain and senses v3.
- A **fresh** brain: 64 wide, 2 layers, byte vocabulary (256), AdamW, learning rate 0.01. The sense adapter learns at 0.1 × that, with the context vector on.
- **4,000 training steps**, one random training pair per step. Seed 1, and seeds 2 and 3 if time allows.
- Eyes learn their texture filters from 2,000 random **training** photos, without labels, before training starts.

## Measures (on the test side only)

1. **Picks the right caption:** for each test item, the caption with the lowest mean loss per token, among all the task's captions. Reported as accuracy with a 95% Wilson interval, next to chance.
2. **Says it exactly:** greedy decoding with no prompt, up to 20 bytes, must equal the right caption.
3. **What the features can carry:** a linear probe (softmax regression, standardised, 300 full-batch Adam steps, L2 1e-3) on the same features, same split. Images use pooled summary + all 16 tokens; sounds use pooled summary + the stream resampled to 16 slices.
4. **Reference for photos:** the same probe on raw pixels (3,072 numbers).

Results go to `results.jsonl`, one line per run, with code and data hashes. Tables are generated from that file by `table.js`, never typed by hand.

## Kehai's guesses before running

Recorded only so we can see how wrong they were: cat-dog 58–68%, cifar10 20–30%, words 40–70%.

## Not claimed

These are small synthetic-scale models on tiny inputs. No comparison with published systems is intended or valid.
