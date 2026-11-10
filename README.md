# Handwriting Recognition: Rebuild (English + Hindi)

A page-in, text-out handwriting recognition system for **English and Hindi**, rebuilt from my 2023 final-year project.

> **Status: Phase 0 (foundation).** The repo currently holds the archived 2023 code (`legacy/`), the evaluation metrics, and the plan. The new pipeline lands phase by phase, and every phase is tagged with measured results in [`results/`](results/).


## Design principle: algorithms first, models where they earn it

If a classical algorithm gets reliable results on cheap compute, it stays. A learned model is added to a stage only when measurements show the algorithm falling short, and even then it runs only on the inputs the algorithm can't handle. **Compute is a first-class metric:** every result is reported with its cost next to its accuracy.

| Stage | Default (classical / cheap) | Escalates to a model when… |
|---|---|---|
| Cleanup | Deskew, illumination normalization, median filter, Sauvola binarization, slant correction | never planned |
| Line segmentation | Projection profiles + connected components | lines are curved, crowded or fail sanity checks |
| Hindi word split | Gaps found after locating the shirorekha (header line) | words merge |
| Script ID | Rule: Devanagari's header line gives a strong horizontal-projection peak | the rule's measured accuracy falls short |
| Recognition | Small, fast CTC model on every line | confidence is low → TrOCR / PARSeq → full ensemble vote |
| Correction | Lexicon + n-gram rescoring | optional constrained LLM pass |

## Additional angles

1. **Skeleton as a second input.** The recognizer gets the stroke skeleton (from a NumPy skeletonizer) and a distance transform as well as the pixels. Tested with ablations on cursive English and Devanagari.
2. **Cost-aware cascade + ensemble.** The cheap model answers first; uncertain lines escalate. Reported as an accuracy-vs-compute curve.
3. **Few-shot writer adaptation.** LoRA adapters personalize the recognizer to one writer from about 20 lines.
4. **Privacy-first.** Quantized models run fully offline; nothing leaves the device.

## Reconstruction roadmap

| Phase | Work | Done when |
|---|---|---|
| P0 | Repo, environment, data scripts, evaluation harness | Harness runs on IAM + IIIT Hindi |
| P1 | Baselines: CTC (PyTorch), TrOCR (English), PARSeq (Hindi) | Baseline numbers logged |
| P2 | Classical cleanup + NumPy skeletonizer | Cleanup ablation table |
| P3 | Skeleton input (angle 1) | With/without table per script |
| P4 | Page pipeline: lines, Hindi words, script ID | End-to-end CER on real note pages |
| P5 | Cascade + ensemble + correction (angle 2) | Accuracy-vs-compute curve |
| P6 | Writer adaptation (angle 3) | Adaptation curve |
| P7 | Offline app: FastAPI + web UI, ONNX, Docker | Runs offline on an M4 Mac Mini |
| P8 | Technical report | Honest write-up of every result |

Details: [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Repository layout

```
htr-rebuild/
├── htr/            new package: data/ (manifests, prep), eval/ (metrics, scoring CLI), baselines/
├── tests/          pytest suite
├── results/        results tables per phase
├── docs/           status audit + roadmap
├── data/           not committed; see data/README.md
└── legacy/         archived 2023 code (read-only, tagged legacy-partial-23)
```

## Getting started

```bash
# Python 3.10+; uv recommended (pip works too)
uv sync --extra dev --extra data
uv run pytest

# Download + export datasets to data/ (not committed)
uv run python -m htr.data.prepare iam hindi

# Score any predictions file against a manifest
uv run python -m htr.eval.run --manifest data/iam/test.jsonl --predictions runs/<model>/iam-test.jsonl
```

## Results

| Model | Data | CER | Notes |
|---|---|---|---|
| Legacy CRNN (2019 upstream checkpoint) | IAM lines, validation | 8.65%* | Not trained by us. *Non-standard CER: see [`results/p0-legacy.md`](results/p0-legacy.md) |
| External reference: PyLaia (Teklia), no LM | IAM lines, RWTH test | 8.44% | Published CRNN-style baseline on the same split we use (WER 24.51%) |
| External reference: PyLaia (Teklia), 6-gram LM | IAM lines, RWTH test | 7.50% | Same model with a character language model (WER 20.98%) |

## Credits

- The legacy recognizer is based on [sushant097/Handwritten-Line-Text-Recognition-using-Deep-Learning-with-Tensorflow](https://github.com/sushant097/Handwritten-Line-Text-Recognition-using-Deep-Learning-with-Tensorflow) by Gautam Sushant (2019, Apache-2.0), which builds on [githubharald/SimpleHTR](https://github.com/githubharald/SimpleHTR).
- Datasets: IAM Handwriting Database; IIIT-INDIC-HW-WORDS (CVIT, IIIT Hyderabad).

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
