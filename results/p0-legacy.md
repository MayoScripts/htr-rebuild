# P0: legacy reference point

| Model | Data | Reported | Metric used | Trained by us |
|---|---|---|---|---|
| Upstream CRNN, `snapshot-24` (2019) | IAM lines, upstream validation split | 8.65% | legacy CER (below) | No |
| Upstream CRNN, `snapshot-38` (2019) | IAM lines, upstream validation split | 10.62% | legacy CER | No |

**Caveat: these numbers aren't standard CER.** `legacy/src/main.py::validate()` averages per-line `edits / max(len(prediction), len(ground_truth))`. Standard CER is `total edits / total ground-truth characters`. The `max(...)` denominator makes the legacy number lower. The split is also a random 95/5 cut of lines, not a writer-independent split.

**Action (P1):** retrain the same architecture in PyTorch (B0) and report standard CER on the IAM writer-independent test split. That number, not 8.65%, is the baseline the rebuild must beat.
