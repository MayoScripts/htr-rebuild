# Results

Character error rate (CER) and word error rate (WER) on held-out test sets.

## How they were measured

- **One scoring run per number.** Every number here comes from a single run on 14 Dec 2026 at commit `0bf10cc`.
  IAM and Hindi test had been scored before with an older protocol (batched, unpadded); those results are in
  the history and differ by at most 0.02 points. Checkpoints were chosen on validation sets, never on test
  (`crnn-iam-gnhk-v1` on IAM validation only).
- **Commit ID.** `0bf10cc`, cited above and in the score files, is commit `899b4b8` in this repository.
- **One line at a time.** Batch size 1, each line padded on the right to a multiple of 32 px, as the current
  training code pads its batches.
- **Greedy decoding**, unless a row says "+ char LM".
- **CER** is character edits divided by reference characters; **WER** is the same over words. Both sides are
  Unicode-normalized (NFC) and runs of whitespace collapsed first.
- **Spacing ignored:** IAM's labels put a space before punctuation ("word .") and GNHK's don't ("word.").
  This column maps both styles to one, so models trained on either can be compared.
- **Intervals** are 95% bootstrap intervals (20,000 resamples), computed from the prediction files: over lines
  for IAM and Hindi, over pages for GNHK, whose lines cluster by page and writer. IAM has no writer ids here,
  so its intervals are probably too narrow.
- **Time** is per line, model plus decoding, on a laptop RTX 3060, without loading and resizing the image or
  the first (warm-up) line: median / 90th percentile.

## IAM: scanned English lines

2,915 test lines, RWTH split.

| Model | CER | WER | CER, spacing ignored | ms per line |
|---|---|---|---|---|
| `crnn-iam-v0` | 6.41% [6.15, 6.69] | 21.86% | 6.38% | 23 / 42 |
| `crnn-iam-v1-s0` | 5.94% [5.68, 6.21] | 20.35% | 5.92% | 24 / 41 |
| `crnn-iam-v1-s1` | 6.06% [5.80, 6.31] | 20.51% | 6.04% | 24 / 42 |
| `crnn-iam-v1`, mean of both | 6.00% | 20.43% | 5.98% | |
| `crnn-iam-gnhk-v1` | 9.01% | 41.19% | 6.37% | 24 / 42 |
| `crnn-iam-v0` + char LM | 4.59% [4.35, 4.84] | 13.94% | 4.58% | 44 / 65 |
| `crnn-iam-v1-s0` + char LM | 4.42% [4.19, 4.66] | 13.74% | 4.39% | 43 / 64 |
| Puigcerver 2017 | 5.8% | 18.4% | | |
| Puigcerver 2017 + word LM | 4.4% | 12.2% | | |

- The two seeds of `crnn-iam-v1` are 0.12 points apart, a rough guide to run-to-run noise: treat differences
  of a few tenths between single runs with care.
- `crnn-iam-v0` and `crnn-iam-v1` share the model and optimizer settings. v1 was trained with newer code: training
  batches padded to multiples of 32 px, and early stopping that needs a 0.5% gain to count as progress.
- A max-pooling variant was also scored on IAM test, with the older protocol (7.02%, 4.87% with the char LM).
  It was worse on validation too and was not carried forward.
- `crnn-iam-gnhk-v1` writes punctuation the GNHK way, so plain CER counts each such mark against it.
  Compare it on the spacing-ignored column.
- The char LM is a character 6-gram trained on IAM's training text only: beam 16, weights tuned on
  validation (alpha 0.8, beta 2.0).
- Puigcerver 2017 is a reference, not a like-for-like comparison: same 2,915 test lines, but 6,161 training
  lines at 128 px, contractions re-attached, and a word trigram LM (50,000 words) trained on IAM plus three
  other English text collections.

## GNHK: phone photos of English notes

2,222 test lines from 172 pages.

| Model | CER | WER | CER, spacing ignored | ms per line |
|---|---|---|---|---|
| `crnn-iam-v1-s0` | 37.16% [33.36, 41.10] | 84.72% | 35.50% | 12 / 27 |
| `crnn-iam-gnhk-v1` | 13.37% [11.43, 15.58] | 41.63% | 13.30% | 12 / 25 |

- The GNHK copy used here (see the data page) has word boxes but not GNHK's line index. Lines are rebuilt
  from the boxes, so the numbers can't be compared with published GNHK results.
- 240 test lines, mostly one or two words, have the same text as a training line. Without them,
  `crnn-iam-gnhk-v1` scores 13.78% (spacing ignored).

## IIIT-HW-Dev: handwritten Hindi words

12,869 test words.

| Model | CER | Word accuracy | ms per word |
|---|---|---|---|
| `crnn-iiithwdev-v1` | 4.21% [4.04, 4.39] | 81.8% | 7 / 9 |

- Single words from 12 writers. Every test word also occurs in training: the test measures new
  handwriting, not new words.
- Validation: 6.29% CER. Best epoch 87. Training (100 epochs planned) was resumed once, on newer code, at
  epoch 58, and ended in a crash during epoch 96.

## Reproduce

Datasets first: [`../data/README.md`](../data/README.md). Checkpoints aren't published. The commands below
retrain each recipe with the current code (2 to 4 hours each on a laptop RTX 3060, about 8 for Hindi); expect
differences of about 0.1 to 0.2 points. `crnn-iam-v0` and most of `crnn-iiithwdev-v1` were trained on older code.

```sh
# train (one run each; seed 0 unless given)
uv run python -m htr.recog.train --data data/iam --name crnn-iam-v1-s0
uv run python -m htr.recog.train --data data/iam --name crnn-iam-v1-s1 --seed 1
uv run python -m htr.recog.train --data data/mix-iam-gnhk --name crnn-iam-gnhk-v1
uv run python -m htr.recog.train --data data/hindi --name crnn-iiithwdev-v1 --batch-size 64

# score one row
uv run python -m htr.recog.predict --ckpt runs/crnn-iam-v1-s0/best.pt \
    --manifest data/iam/test.jsonl --out runs/crnn-iam-v1-s0/iam-test.jsonl
uv run python -m htr.eval.run --manifest data/iam/test.jsonl \
    --predictions runs/crnn-iam-v1-s0/iam-test.jsonl

# + char LM
uv run python -m htr.recog.lm build --manifest data/iam/train.jsonl --order 6 --out runs/lm/iam-char6.json.gz
uv run python -m htr.recog.predict --ckpt runs/crnn-iam-v1-s0/best.pt \
    --manifest data/iam/test.jsonl --out runs/crnn-iam-v1-s0/iam-test-lm.jsonl \
    --lm runs/lm/iam-char6.json.gz --alpha 0.8 --beta 2.0
```

## Score files

[`scores/`](scores/) holds one file per row, `<model>[-lm].<test set>.json` (`-lm`: decoded with the char LM),
for example `crnn-iam-v1-s0.iam-test.json`. Each records the checkpoint, settings, machine and scoring commit
behind its numbers; intervals are not in them. Paths inside use the original run folder names: `b0-iam` =
`crnn-iam-v0`, `b0r-iam` = `crnn-iam-v1-s0`, `b0r-s1-iam` = `crnn-iam-v1-s1`, `b0mix-iam-gnhk` =
`crnn-iam-gnhk-v1`, `b0-hindi` = `crnn-iiithwdev-v1`.
