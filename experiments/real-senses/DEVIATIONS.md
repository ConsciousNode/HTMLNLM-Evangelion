# Changes from PROTOCOL.md

Each change, why, and when, made before or after seeing which results.

1. **Linear probes train on a random 5,000 training items**, not the whole training side. The protocol didn't fix a number, but its wording suggests the full split. Full-batch training on 50,000 photos takes far too long on a CPU. Made before any result existed, after a 20-step timing run that printed no measures.

2. **Added after seeing the first words result:** a second "picks the right caption" measure that compares each caption's *total* loss (its whole probability) instead of its mean loss per byte. The committed measure favoured the longest caption: on spoken words it picked "right." for 654 of 872 clips. Both measures are reported; the committed one is not replaced. The cat-dog captions have equal lengths, so both measures agree there.
