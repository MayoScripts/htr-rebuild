# Legacy (2023): archived, read-only

The handwriting recognizer as it stood at the end of the 2023 final-year project. Kept for reference; nothing in `htr/` depends on it.

## Provenance

- **Upstream:** [sushant097/Handwritten-Line-Text-Recognition-using-Deep-Learning-with-Tensorflow](https://github.com/sushant097/Handwritten-Line-Text-Recognition-using-Deep-Learning-with-Tensorflow) (Sushant Gautam, 2019, Apache-2.0), itself based on [SimpleHTR](https://github.com/githubharald/SimpleHTR) (Harald Scheidl, 2018, MIT, see [LICENSE-SimpleHTR](LICENSE-SimpleHTR)).
- **Our 2023 change:** the web demo returns and displays the spell-corrected text next to the raw recognition (`main.py`, `upload.py`, `templates/complete.html`). `templates/upload.html` has a new heading, with the logo and one decoding option commented out.
- Upstream also ships TF1 and TF2-compat variants (`src_tensorflow1/`, `src_tensorflow2/`). Only the working copy is archived here.

## What it is

```
Flask (upload.py, :4555) → save image → main.infer_by_web()
  → SamplePreprocessor: grayscale, fit to 800×64, transpose
  → Model (TF1 graph): 7× conv + LeakyReLU (+2 batch-norm) → 2-layer BiLSTM (512) → CTC greedy decode
  → SpellChecker (autocorrect) → complete.html shows raw + corrected text
```

## Running it (historical)

Python 3.7, TensorFlow 1.x, Flask, OpenCV, numpy, editdistance, and `autocorrect` **before 1.0** (the `from autocorrect import spell` API was removed later). TF 1.x doesn't install on current Python, so this is documentation, not a supported path.

Not included in this repo:

- **Weights:** `model/snapshot-24.*`, the upstream 2019 checkpoint (108 MB, too large for GitHub). The upstream README links the trained model.
- **Sample and batch-padding images:** `data/testImage1.png` and `data/check_image/a (1..9).png`, IAM-derived and not redistributed here. `main.load_different_image()` needs them, because the model only decodes fixed batches of 10.
- **Corpus / word lists** for word-beam-search (`data/corpus.txt`).

## Known issues

1. The model graph is rebuilt in the default TF graph on every web request: slow, and likely to fail on the second request in the same process.
2. Fixed batch size: one real image is padded with 9 filler images before decoding.
3. Word-beam-search mode can't work: `TFWordBeamSearch.so` is absent and `FilePaths.wordCharList.txt` / `FilePaths.corpus.txt` are attribute errors.
4. `templates/Error.html` is referenced but doesn't exist, and its render isn't returned, so unsupported files still go through.
5. Training-time augmentation is dead code: `DataLoader.getNext()` never passes `dataAugmentation` to the preprocessor.
6. `validate()` computes CER as the mean of per-line `edits / max(len(pred), len(gt))`. That understates the standard `edits / len(gt)` CER (see Numbers below).
7. `SamplePreprocessor.wer` uses a `uint8` matrix, so it overflows on lines over 255 words.
8. `mustRestore=False` at inference: if the checkpoint is missing, it silently runs with random weights.
9. `upload.py` starts Flask with `debug=True`. The Werkzeug debugger allows code execution from the browser, so never run it on a reachable interface.
10. `src/static/` vendors jQuery 3.2.1 and Bootstrap 3.3.7, both with known XSS advisories (jQuery: CVE-2019-11358, CVE-2020-11022, CVE-2020-11023; Bootstrap: CVE-2018-14040, CVE-2018-14042, CVE-2019-8331). They are kept only as part of the archive.

## Numbers

The upstream 2019 checkpoint `snapshot-24` records 8.65% CER (`model/accuracy.txt`) on its own
validation cut: the last 5% of the data file, in order, not a writer-independent split. That CER divides each
line's edits by the longer of prediction and reference, which reads lower than standard CER. It was not
trained in this project, and its number is not comparable with [`results/`](../results/).
