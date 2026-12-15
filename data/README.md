# Data

Nothing in `data/` is committed. Each dataset is exported to `data/<name>/` as images plus a manifest.

| Name | What it is | Unit | Train / val / test |
|---|---|---|---|
| `iam` | IAM: scanned English lines, writer-independent split | line | 6,482 / 976 / 2,915 |
| `hindi` | IIIT-HW-Dev: handwritten Hindi words, official split | word | 69,853 / 12,708 / 12,869 |
| `gnhk` | GNHK: phone photos of English notes | line | 6,232 / 738 / 2,222 |
| `mix-iam-gnhk` | IAM + GNHK train, punctuation spaced as in GNHK | line | 12,714 / 976 / |

## Get it

```sh
uv sync --inexact --extra data
uv run python -m htr.data.prepare iam hindi                    # from Hugging Face, pinned revisions
uv run python -m htr.data.gnhk --raw data/raw/gnhk --out data/gnhk
uv run python -m htr.data.mix --out data/mix-iam-gnhk \
    --train data/iam data/gnhk --val data/iam --natural
uv run python -m htr.data.verify data/iam data/hindi data/gnhk
```

GNHK has no official Hugging Face release, and the download page its [project](https://github.com/GoodNotes/GNHK-dataset)
links to no longer works. We used a [Kaggle copy](https://www.kaggle.com/datasets/evandu/gnhk-dataset) of the SageMaker-format
release (687 pages); unzip it so that `data/raw/gnhk/train_data` and `data/raw/gnhk/test_data` exist.

## Layout

```
data/<name>/
  DATASET.json                 source, counts (and the pinned revision for Hugging Face datasets)
  train.jsonl  val.jsonl  test.jsonl
  images/<split>/<id>.png      .jpg for GNHK; a mix has no images or test split and points into its sources
```

One manifest line per sample: `id`, `image` (relative to the manifest), `text`, `split`, `script`, `source`.

## Notes

- **IAM** comes from `Teklia/IAM-line`, lines resized to 128 px high. Free for non-commercial research.
- **IIIT-HW-Dev** comes from `c3rl/IIIT-INDIC-HW-WORDS-Hindi`. 12 writers; every test word also occurs in
  training, so its test measures new handwriting, not new words. Research use.
- **GNHK**: the copy used here has word boxes but not GNHK's line index, so lines are rebuilt from the boxes along their slant; lines holding the
  markers for maths, scribbles or illegible words are skipped. Validation is 10% of the training pages. CC BY 4.0.
- **Punctuation spacing:** IAM's labels put a space before punctuation ("word ."), GNHK's don't ("word.").
  The mix uses GNHK's style everywhere (`htr/data/textstyle.py`).
