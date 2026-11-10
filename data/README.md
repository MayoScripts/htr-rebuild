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

**Later phases:** full IAM *forms* (pages) from the FKI site for the page pipeline (P4), and a private `personal/` set of your own handwriting. Neither is ever committed.
