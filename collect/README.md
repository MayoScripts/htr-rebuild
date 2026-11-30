# Real-world test set: prompt sheets

Writers copy printed lines by hand and photograph the pages, so every transcript is known
in advance. These pages are the real-world test set: messy phone photos of whole pages,
which IAM cannot measure.

- `prompt-sheets.pdf`: instructions plus 8 sheets of 12 lines (EN-1 to EN-4, HI-1 to HI-4).
- `prompts.jsonl`: ground truth per line (`id` = `<sheet>-<line>`, NFC text). The margin
  number is not part of the transcript.
- `in_charset: false` marks the 7 lines that deliberately use characters the current
  models cannot output (Latin digits and English inside Hindi). Score them separately.
- Regenerate the ground truth: `python collect/make_prompts.py`.

## Filing photos

`data/own/raw/<writer>/<sheet>.jpg`, e.g. `data/own/raw/W03/HI-2.jpg` (`data/` is never
committed). Writer codes only, never names. The split is by writer: a writer is either
test or train, never both.

Pages stay private unless the writer wrote "OK to publish" next to their code.
