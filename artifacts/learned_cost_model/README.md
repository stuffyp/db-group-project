# Learned Cost Model Artifacts

Generated data, model weights, and reports live under this directory during local
experiments. The subdirectories are git-ignored because they contain one-off
training artifacts rather than source code.

- `raw/`: sampled entries, JSONL collection runs, and flattened raw CSV.
- `processed/`: cleaned and relabeled training data.
- `models/`: trained `.joblib` model artifacts.
- `reports/`: metrics, model cards, audits, and optimizer replay CSVs.
