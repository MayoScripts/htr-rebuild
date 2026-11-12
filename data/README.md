# Data (not committed)

Datasets are exported locally by `htr.data.prepare` and never committed (see `.gitignore`).

```bash
uv sync --extra data
uv run python -m htr.data.prepare iam --limit 50     # smoke test first
uv run python -m htr.data.prepare iam hindi          # full export
```

| Name | Source (Hugging Face) | Unit | Split (train / val / test) | Notes |
|---|---|---|---|---|
| `iam` | `Teklia/IAM-line` | line | 6,482 / 976 / 2,915 (RWTH, writer-independent) | Pre-resized by Teklia to 128 px height. Original: IAM Handwriting DB (FKI), free for non-commercial research |
| `hindi` | `c3rl/IIIT-INDIC-HW-WORDS-Hindi` | word | ~69.9k / 12.7k / 12.9k (official IIIT-HW-Dev split) | Parquet mirror of IIIT-HW-Dev (CVIT, IIIT Hyderabad); research use |

Exported layout (images converted to grayscale PNG):

```
data/<name>/
├── DATASET.json                 repo, pinned revision, per-split stats
├── train.jsonl  val.jsonl  test.jsonl
└── images/<split>/<id>.png
```

Each manifest line: `{"id", "image", "text", "split", "script", "source"}`, with `image` relative to the manifest.

**Verify after every export:** `uv run python -m htr.data.verify data/iam data/hindi` writes `VERIFY.json` per dataset.

Known properties (verified 2026-11-07):

- **iam:** clean. No cross-split duplicates; 0.07% of test lines also appear in train.
- **hindi:** no image leaks, but **100% of test words also appear in train labels**. The official split is closed-vocabulary (unseen *handwriting*, known *words*), so Hindi test CER doesn't measure unseen-word generalization, and lexicon correction will look unusually strong. Unseen-word evaluation comes from other sets later.
- **hindi:** ~2.6% of labels use precomposed nukta letters (U+0958–U+095F), which NFC decomposes. The scorer normalizes both sides; training must NFC-normalize labels too.

**Later phases:** full IAM *forms* (pages) from the FKI site for the page pipeline (P4), and a private `personal/` set of your own handwriting. Neither is ever committed.
