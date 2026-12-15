# Real-world test set: prompt sheets

Writers copy printed lines by hand and photograph the pages, so every transcript is known
in advance. The photos will form a real-world test set (collection under way): messy phone
photos of whole pages, which IAM cannot measure. Scoring them needs line finding, which
isn't built yet.

- `prompt-sheets.pdf`: instructions plus 8 sheets of 12 lines (EN-1 to EN-4, HI-1 to HI-4).
- `prompts.jsonl`: ground truth per line (`id` = `<sheet>-<line>`, NFC text). The margin
  number is not part of the transcript.
- `in_charset: false` marks the 7 lines that deliberately use characters outside the models'
  alphabets (Latin digits and punctuation, and English inside Hindi). Score them separately.
- The current Hindi model reads single words, so the Hindi lines can't be scored until a Hindi
  line model exists.
- Regenerate the ground truth: `python collect/make_prompts.py`.

## Filing photos

`data/own/raw/<writer>/<sheet>.jpg`, e.g. `data/own/raw/W03/HI-2.jpg` (`data/` is never
committed). Writer codes only, never names. The split is by writer: a writer is either
test or train, never both.

Pages stay private unless the writer wrote "OK to publish" next to their code.
