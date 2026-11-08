# Status audit (November 2026)

An audit of everything salvaged from the 2023 project before the rebuild started.

## What survived

- The legacy line recognizer and Flask demo (see `legacy/README.md`), using upstream code plus the autocorrect wiring.
- Two upstream checkpoints from 2019, at 8.65% and 10.62% validation "CER" on IAM lines (legacy metric). Neither was trained by us.
- About 50 single-line test images used with the demo in 2023 (kept privately, not in this repo).
- Every TensorBoard log from 2023 is from demo runs. No training run of ours was preserved.

## Not preserved in the code

- A classical preprocessing pipeline (noise filtering, binarization, contours, skeletonization, normalization).
- Page / line / word segmentation.
- Transformer-based recognizers.
- Recognizers for Hindi (and Kannada / Telugu), built by a teammate.
- A dedicated cursive recognizer.
- Working language-model decoding.
- Reported benchmark results produced by this code.

**Policy:** the code is the source of truth. Each missing component is rebuilt in a roadmap phase and only claimed once it has measured results in `results/`.

## Scope decisions

- **Languages:** English + Hindi. Kannada and Telugu are parked; the pipeline is designed so a new script means adding a recognizer and a script-ID label.
- **Algorithms first:** classical methods wherever they're reliable; models only where they beat the algorithm on accuracy per compute.
- **Goal:** a portfolio-grade, reproducible system that becomes a usable offline tool.
