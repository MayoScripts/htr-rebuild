# Roadmap

Each phase ends with a git tag (`p0-foundation`, `p1-baselines`, …) and a results file in `results/`.

| Phase | Work | Done when |
|---|---|---|
| **P0 Foundation** | Repo, environment, dataset download scripts, evaluation harness (CER/WER/exact-match, Unicode-aware) | Harness runs on IAM and IIIT Hindi with a trivial model |
| **P1 Baselines** | B0: CRNN-CTC retrained in PyTorch · B1: TrOCR fine-tune (English) · B2: PARSeq reproduction (Hindi) | All three logged with standard CER, 3 seeds |
| **P2 Cleanup + skeletonizer** | Classical cleanup module (each step switchable); NumPy skeletonizer (Zhang-Suen / Guo-Hall), checked against scikit-image | Ablation table: each step on/off |
| **P3 Skeleton input** | Cheap: skeleton + distance transform as extra channels. Full: parallel encoder + cross-attention | With/without table per script, cursive subset |
| **P4 Page pipeline** | Projection-profile line segmentation (learned-detector fallback), shirorekha-based Hindi word split, rule-based script ID | End-to-end CER on photographed note pages |
| **P5 Cascade + ensemble** | Confidence-calibrated escalation, ROVER-style voting, lexicon + n-gram correction, distillation | Accuracy-vs-compute curve; distilled model close to the ensemble |
| **P6 Writer adaptation** | LoRA adapters from 0/10/20/50 of one writer's lines | Adaptation curve on held-out lines |
| **P7 Offline tool** | FastAPI + web UI with box overlay, quantized ONNX, Docker | Runs offline on an M4 Mac Mini; latency reported |
| **P8 Write-up** | README, model cards, technical report | Every claim backed by a results file |

## Evaluation rules

- Writer-independent splits only (IAM standard split; IIIT official splits).
- Standard CER = total edit distance / total reference characters, after Unicode NFC normalization.
- Every headline number: 3 seeds, logged run, one command to reproduce.
- Every result is reported with time per line and per page.
