# P1: baselines

## B0: CRNN-CTC, English (IAM lines, RWTH split)

| Model | Split | N | CER | WER | Exact line | Time/line | Notes |
|---|---|---|---|---|---|---|---|
| **B0 CRNN-CTC (ours), seed 0** | test | 2,915 | **6.42%** | **21.85%** | 24.25% | 22.6 ms (RTX 3060, batch 32) | 8,060 char edits / 125,615 ref chars; best epoch selected on val |
| B0 + char 6-gram LM (ours) | test | 2,915 | 4.60% | 13.93% | 37.46% | 38.5 ms | prefix beam 16; LM weights tuned on val (alpha 0.8, beta 2.0) |
| B0, same checkpoint | val | 976 | 4.13% | 15.57% | - | - | val was used for model selection, so it's optimistic |
| Puigcerver 2017 / Laia, no LM (external) | test | 2,915 | 5.8% | 18.4% | - | - | the reference CNN + 1D-BiLSTM recipe; same (Aachen/RWTH) split; 128 px input, 5 BiLSTM layers, ~9.6M params |
| Puigcerver 2017 / Laia + n-gram LM (external) | test | 2,915 | 4.4% | 12.2% | - | - | published |
| Teklia PyLaia, no LM (external) | test | 2,915 | 8.44% | 24.51% | - | - | published; same split; 128 px input |
| Teklia PyLaia + 6-gram char LM (external) | test | 2,915 | 7.50% | 20.98% | - | - | published |

**Reading:** B0 sits between the two published CRNN references on the same split: ahead of Teklia's PyLaia numbers (8.44%), behind Puigcerver's original recipe (5.8%), which uses twice the input height and five BiLSTM layers. With a character LM, B0 reaches 4.60% CER / 13.93% WER against Puigcerver's 4.4% / 12.2% with an n-gram LM. The gap to close without an LM is ~0.6 points CER.

Sources: [Puigcerver 2017, ICDAR](https://doi.org/10.1109/ICDAR.2017.20) (numbers from the Laia IAM recipe that reproduces the paper); Teklia's PyLaia model card.

**Caveats:**
- **Single seed.** Headline numbers need 3 seeds (seeds 1–2 pending).
- **Pipeline changes since B0 don't touch IAM.** B0 was trained on 14 Nov 2026 at commit `c70b94d`. Later commits augment at 2x target height (IAM lines are already 128 px = 2x, so nothing changes) and stop early with a 0.5% *relative* min-delta (~0.0002 CER at this level). Retraining from today's code is a near-reproduction: `b0r-iam` (seed 0) and `b0r-s1-iam` (seed 1) measure run-to-run spread.
- **Scored at batch 32, which isn't batch-invariant.** The BiLSTM reads the padding in a batch: on 150 val lines, 11% of outputs differ from batch-1 inference and CER moves by 0.05 points. Scoring is at batch 1 from 9 Dec on.
- **Tokenized labels.** IAM labels split punctuation off ("Exchange ."), so WER counts each mark as a word. Scores now also report `cer_ps` / `wer_ps`, which ignore punctuation spacing: B0 test 6.42% / 23.26%, B0 + LM 4.62% / 15.10%. Use these when comparing with natural-text data (GNHK, prompt sheets).
- **Not an identical setup to the references:** we use 64 px input height, they use 128, and augmentation differs.
- **The legacy 8.65% isn't comparable** (non-standard CER, random split). A `--no-augment` run will show what augmentation is worth.

**Training:** `uv run python -m htr.recog.train --data data/iam --name b0-iam` on the Zephyrus (RTX 3060 laptop, CUDA, fp16). 10.06M params, batch 16, AdamW 3e-4, LR halved on 5-epoch plateaus, early stop after 15 epochs without improvement. Best val at epoch 64, stopped at 79, ~2.1 h total (~85 s/epoch). Training augmentation on (slant, rotation, stroke width, blur, contrast, noise, stretch).

**Reproduce** (scoring this checkpoint at the batch size used for the table; retraining from current code is a near-reproduction, see caveats):
```bash
uv run python -m htr.recog.predict --ckpt runs/b0-iam/best.pt --manifest data/iam/test.jsonl --out runs/b0-iam/iam-test.jsonl
uv run python -m htr.eval.run --manifest data/iam/test.jsonl --predictions runs/b0-iam/iam-test.jsonl --label "B0 CRNN-CTC" --out results/b0-iam-test.json
```

## Pending

| Run | Purpose |
|---|---|
| B0 Hindi (`b0-hindi`) | Hindi word baseline (closed-vocabulary caveat, see `data/README.md`) |
| B0 recipe re-run, seed 0 (`b0r-iam`) and seed 1 (`b0r-s1-iam`) | Run-to-run spread; scored on val |
| B0 IAM `--no-augment` | Measures the augmentation's contribution |
| B1 TrOCR (English), B2 PARSeq (Hindi) | Pretrained-transformer baselines |
