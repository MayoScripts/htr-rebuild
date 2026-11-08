# Data (not committed)

Datasets are downloaded locally and never committed (see `.gitignore`). Download scripts arrive in P0.

| Dataset | Use | Access |
|---|---|---|
| IAM Handwriting Database | English lines | Free registration at fki.inf.unibe.ch; research-use licence |
| IIIT-INDIC-HW-WORDS (Hindi) | Hindi words | cvit.iiit.ac.in; research-use |
| IIIT-Indic-HW-UC | Hindi, camera-captured robustness | cvit.iiit.ac.in |
| Personal test set | Writer adaptation + end-to-end pages | Private; never committed |

Expected layout:

```
data/
├── iam/
├── iiit_hindi/
└── personal/
```
