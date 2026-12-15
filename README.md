# htr

Handwriting in, text out. English and Hindi, offline, small enough for a laptop.

> Status: reads single lines of English handwriting and single Hindi words.
> Whole pages are next.

## How it works

```
line image ─► CNN ─► BiLSTM ─► CTC ─► text
  64 px high                          └─ optional: beam search + character language model
```

One pass per line, any width, no fixed output length.

## Model

| | |
|---|---|
| Architecture | CRNN: 7 convolution layers, 2 BiLSTM layers (256 units), CTC |
| Size | 10M parameters |
| Input | one text line, scaled to 64 px high |
| Decoding | greedy, or beam search (16) with a character 6-gram LM |
| Training | AdamW 3e-4, batch 16 (Hindi 64), up to 100 epochs; 2 to 4 hours on a laptop RTX 3060 (Hindi about 8) |
| Speed | about 24 ms per line on that GPU (median; about 42 ms at the 90th percentile) |

## Data

| Dataset | What it is | Train / test |
|---|---|---|
| IAM | scanned English lines | 6,482 / 2,915 lines |
| GNHK | phone photos of English notes | 6,232 / 2,222 lines |
| IIIT-HW-Dev | handwritten Hindi words | 69,853 / 12,869 words |

## Results

| Model | Trained on | IAM | GNHK | Hindi |
|---|---|---|---|---|
| `crnn-iam-v1` | IAM | 6.0% | 35.5% | |
| `crnn-iam-v1-s0` + char LM | IAM | 4.4% | | |
| `crnn-iam-gnhk-v1` | IAM + GNHK | 6.4% | 13.3% | |
| `crnn-iiithwdev-v1` | IIIT-HW-Dev | | | 4.2% |

Character error rate on each test set; each number comes from a single scoring run. `crnn-iam-v1` on IAM is the
mean of two training seeds; its other numbers are seed 0. Spaces before punctuation are ignored when scoring,
because IAM's labels put them in and GNHK's don't.
Adding phone photos to training cuts errors on photos by 63% and costs 0.4 points on scans.
For reference, the classic CNN-BiLSTM of Puigcerver (2017) reports 5.8% on IAM, 4.4% with a word language model.

Full tables, word error rates and conditions: [`results/`](results/).

## Quick start

Needs Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --extra data --extra train
uv run python -m htr.data.prepare iam              # more datasets: data/README.md
uv run python -m htr.recog.train   --data data/iam --name crnn-iam-v1
uv run python -m htr.recog.predict --ckpt runs/crnn-iam-v1/best.pt \
    --manifest data/iam/test.jsonl --out runs/crnn-iam-v1/test.jsonl
uv run python -m htr.eval.run      --manifest data/iam/test.jsonl \
    --predictions runs/crnn-iam-v1/test.jsonl
```

Getting the datasets: [`data/README.md`](data/README.md).

## Layout

```
htr/data     datasets into line manifests, text conventions
htr/recog    the recognizer: model, training, inference, LM decoding
htr/eval     scoring (CER, WER)
htr/synth    synthetic handwriting
collect/     printable sheets for collecting real handwriting
results/     scores and how they were measured
legacy/      the 2023 project, archived
```

## Roadmap

- [x] Line recognizer, trained on scans and phone photos
- [ ] Pages: find the lines, read them in order
- [ ] More real handwriting; Hindi lines
- [ ] Hard lines go to a larger open model
- [ ] Offline app

## Credits

Trained and tested on [IAM](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database),
[GNHK](https://github.com/GoodNotes/GNHK-dataset) (CC BY 4.0) and
[IIIT-HW-Dev](https://huggingface.co/datasets/c3rl/IIIT-INDIC-HW-WORDS-Hindi).
Each dataset keeps its own license. The synthetic-handwriting tools fetch Google Fonts and Wikipedia text
(CC BY-SA); none of the results above use them. The 2023 code in `legacy/` builds on
[Sushant Gautam's line recognizer](https://github.com/sushant097/Handwritten-Line-Text-Recognition-using-Deep-Learning-with-Tensorflow),
itself based on [SimpleHTR](https://github.com/githubharald/SimpleHTR).

Code: Apache-2.0; `legacy/` includes MIT-licensed parts (see [`NOTICE`](NOTICE)).
