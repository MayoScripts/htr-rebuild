# P1: baselines

## B0: CRNN-CTC, English (IAM lines, RWTH split)

| Model | Split | N | CER | WER | Exact line | Time/line | Notes |
|---|---|---|---|---|---|---|---|
| **B0 CRNN-CTC (ours), seed 0** | test | 2,915 | **6.42%** | **21.85%** | 24.25% | 22.6 ms (RTX 3060, batch 32) | 8,060 char edits / 125,615 ref chars; best epoch selected on val |
| B0, same checkpoint | val | 976 | 4.13% | 15.57% | - | - | val was used for model selection, so it's optimistic |
| Teklia PyLaia, no LM (external) | test | 2,915 | 8.44% | 24.51% | - | - | published; same split; 128 px input |
| Teklia PyLaia + 6-gram char LM (external) | test | 2,915 | 7.50% | 20.98% | - | - | published |

**Reading:** B0 cuts character errors by ~24% relative to the comparable published CRNN (8.44% → 6.42%) and beats its LM-assisted version on CER. Its WER is still behind the LM version (21.85% vs 20.98%), which is the gap the P5 lexicon/n-gram correction should close.

**Caveats:**
- **Single seed.** Headline numbers need 3 seeds (seeds 1–2 pending).
- **Trained on an earlier pipeline.** B0 was trained on 14 Nov 2026 at commit `c70b94d` (augmentation at full resolution, no min-delta early stopping). From `f789274`/`21a35d0` on, training augments at 2x target height and stops with a 0.5% relative min-delta, so retraining from today's code is a different run (`b0r-iam`), not a reproduction. Comparisons with later models wait for that run.
- **Not an identical setup to PyLaia:** we use 64 px input height, they use 128, and the augmentation differs. "Beats a comparable published baseline", not "beats PyLaia".
- **The legacy 8.65% isn't comparable** (non-standard CER, random split). A `--no-augment` run will show what augmentation is worth.

**Training:** `uv run python -m htr.recog.train --data data/iam --name b0-iam` on the Zephyrus (RTX 3060 laptop, CUDA, fp16). 10.06M params, batch 16, AdamW 3e-4, LR halved on 5-epoch plateaus, early stop after 15 epochs without improvement. Best val at epoch 64, stopped at 79, ~2.1 h total (~85 s/epoch). Training augmentation on (slant, rotation, stroke width, blur, contrast, noise, stretch).

**Reproduce** (scoring this checkpoint; retraining needs commit `c70b94d`, see caveats):
```bash
uv run python -m htr.recog.predict --ckpt runs/b0-iam/best.pt --manifest data/iam/test.jsonl --out runs/b0-iam/iam-test.jsonl
uv run python -m htr.eval.run --manifest data/iam/test.jsonl --predictions runs/b0-iam/iam-test.jsonl --label "B0 CRNN-CTC" --out results/b0-iam-test.json
```

## Pending

| Run | Purpose |
|---|---|
| B0 Hindi (`b0-hindi`) | Hindi word baseline (closed-vocabulary caveat, see `data/README.md`) |
| B0 IAM seeds 1, 2 | Mean ± spread for the headline number |
| B0 IAM `--no-augment` | Measures the augmentation's contribution |
| B1 TrOCR (English), B2 PARSeq (Hindi) | Pretrained-transformer baselines |
