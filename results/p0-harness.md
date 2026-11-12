# P0: harness sanity checks

Proves the data export and scoring are wired correctly before any model exists. Run on the Mac:

```bash
uv run python -m htr.data.prepare iam hindi
for ds in iam hindi; do
  for kind in empty oracle; do
    uv run python -m htr.baselines.trivial --kind $kind --manifest data/$ds/test.jsonl --out runs/$kind/$ds-test.jsonl
    uv run python -m htr.eval.run --manifest data/$ds/test.jsonl --predictions runs/$kind/$ds-test.jsonl --label $kind
  done
  uv run python -m htr.baselines.trivial --kind mode --manifest data/$ds/test.jsonl --train data/$ds/train.jsonl --out runs/mode/$ds-test.jsonl
  uv run python -m htr.eval.run --manifest data/$ds/test.jsonl --predictions runs/mode/$ds-test.jsonl --label mode
done
```

**Pass criteria:** empty = 100% CER, oracle = 0% CER, mode is a high floor. Test-set sizes: IAM 2,915 lines; Hindi ~12.9k words.

| Model | Data | N | CER | WER | Exact | Time/sample | Missing |
|---|---|---|---|---|---|---|---|
| empty | iam/test | 2915 | 100.00% | 100.00% | 0.00% | - | 0 |
| oracle | iam/test | 2915 | 0.00% | 0.00% | 100.00% | - | 0 |
| mode | iam/test | 2915 | 99.50% | 100.00% | 0.00% | - | 0 |
| empty | hindi/test | 12869 | 100.00% | 100.00% | 0.00% | - | 0 |
| oracle | hindi/test | 12869 | 0.00% | 0.00% | 100.00% | - | 0 |
| mode | hindi/test | 12869 | 104.97% | 100.00% | 0.00% | - | 0 |

**Result: pass.** Run 2026-11-07.

Dataset checks:

| Dataset | Revision | Train / Val / Test | Charset (train) | Notes |
|---|---|---|---|---|
| iam (`Teklia/IAM-line`) | `fbdad97500` | 6,482 / 976 / 2,915 | 79 | Matches the RWTH split. Ground truth keeps IAM's spacing around punctuation (`" Bella "`, `( Parlophone ) ,`); kept as-is because it's the standard benchmark format |
| hindi (`c3rl/IIIT-INDIC-HW-WORDS-Hindi`) | see `data/hindi/DATASET.json` | 69,853 / 12,708 / 12,869 | 108 | Matches the official IIIT-HW-Dev split. Mean word length 6 code points |

CER can exceed 100% (the Hindi `mode` row): a wrong guess longer than the reference adds insertions on top of substitutions.

Integrity check (`htr.data.verify`): **both datasets pass.** No decode failures, orphans, blank images or cross-split duplicate images. Contact sheets (10 random samples per dataset, all splits) confirm labels match images. Hindi caveats (closed vocabulary; precomposed nukta letters) are documented in `data/README.md`.
