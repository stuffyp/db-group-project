# Learned Cost Model Training Summary

This note is the current background and cross-check for the learned cost-model
work. It reflects the refactored pipeline and the full local training run on
May 5, 2026.

## Data Regime

The collected workload is real Palimpzest operator execution data, not a toy
fixture. The generated data is intentionally git-ignored under
`artifacts/learned_cost_model/`; source code lives in `src/learned_cost_model/`,
and `data_collection_v2/` is now only responsible for sampling, collection, and
flattening.

Raw inputs:

- `artifacts/learned_cost_model/raw/entries.json`: 352 sampled question-document entries.
- `artifacts/learned_cost_model/raw/runs/*.jsonl`: append-only operator execution logs.
- `artifacts/learned_cost_model/raw/training_data.csv`: 6,337 flattened execution rows.

Each `entries.json` record contains `document`, `title`, full `text`, `qas_id`,
`question`, gold `answers`, and `is_impossible`. The sample mixes CUAD
contract-review questions and SQuAD paragraph QA questions: 202 CUAD entries,
150 SQuAD entries, 188 answerable entries, and 164 unanswerable entries.

Each raw training row is one measured physical operator/model execution for one
entry. Important raw columns are operator/model metadata, entry metadata,
measured token/cost/latency/quality values, raw operator output, and cache token
counts. The collected operators and models are:

| Physical operator | Raw rows |
|---|---:|
| `LLMConvertBonded` | 1,100 |
| `StemmedConvertBonded` | 1,045 |
| `CascadeConvertBonded` | 1,024 |
| `LLMFilter` | 1,056 |
| `StemmedFilter` | 1,056 |
| `CascadeFilter` | 1,056 |

| Model label | Raw rows |
|---|---:|
| `gpt-4.1` | 2,157 |
| `gpt-5` | 2,098 |
| `gpt-5.2` | 2,082 |

The teammate's preprocessing already did the following:

- `sample.py` sampled `entries.json`.
- `collect.py` ran operators/models and wrote JSONL logs.
- `flatten.py` converted JSONL logs into `training_data.csv`.
- Collection-time quality used token F1 for convert operators and exact filter correctness.

The main caveat is that collection is append-only. If `entries.json` changes,
old execution rows can remain in the flattened CSV. The new cleaner fixes this
by dropping rows whose `(document, qas_id)` is no longer present.

Cleaning and relabeling:

- Output: `artifacts/learned_cost_model/processed/training_data_clean.csv`.
- 6,337 raw rows in, 6,277 clean rows out.
- 60 stale rows dropped.
- Split is by `title`, not by row, to avoid document/question leakage across operator/model variants.
- Current split: 4,381 train rows from 25 titles, 1,243 dev rows from 6 titles, 653 test rows from 4 titles.

The cleaner joins each row with non-leaky source features from `entries.json`:
source text length/count features, question/title/id length features, question
category, input-token features, and operator-family flags. It deliberately
excludes leakage columns such as `answer`, gold answers, source text, question
text, `passed_operator`, `is_impossible`, and all target columns.

Quality is relabeled into:

- `quality_original`: teammate's collection-time score.
- `quality_strict`: normalized SQuAD-style token F1.
- `quality_correctness`: rewards contained correct answers even when verbose, with a small verbosity penalty and explicit null/unanswerable handling.

Mean quality after relabeling:

| Quality column | Mean |
|---|---:|
| `quality_original` | 0.6253 |
| `quality_strict` | 0.6797 |
| `quality_correctness` | 0.7560 |

This addresses the concern that verbose but correct answers were being scored
too harshly.

## Training Regime

Entrypoints:

```bash
python -m learned_cost_model.prepare
python -m learned_cost_model.train
python -m learned_cost_model.audit
python -m learned_cost_model.benchmark_optimizer
```

Targets:

- `cost_per_record`
- `llm_call_duration_secs`
- `output_text_tokens`
- `quality_correctness`
- `selectivity_label` for filters

Models:

- `op_model_mean`: grouped mean baseline by `(physical_op_type, model)`.
- `ridge`: linear baseline with one-hot categorical features.
- `sklearn_hist`: sklearn histogram-gradient boosting.
- `lightgbm`: LightGBM gradient boosting.
- `xgboost`: XGBoost gradient boosting.

The full trainer requires `scikit-learn`, `lightgbm`, `xgboost`, and `joblib` in
the project-local `.venv`. Missing LightGBM/XGBoost fails loudly for full
training.

Generated reports:

- `artifacts/learned_cost_model/reports/metrics.json`
- `artifacts/learned_cost_model/reports/model_performance.csv`
- `artifacts/learned_cost_model/reports/model_cards.md`
- `artifacts/learned_cost_model/reports/audit_report.json`
- `artifacts/learned_cost_model/reports/optimizer_benchmark.csv`

The audit currently passes: no title split leakage, no stale clean rows, no
feature leakage, no absolute local paths in metrics, all model artifacts exist,
metrics/model-performance/model-card reports are consistent, and LightGBM plus
XGBoost are present for every target.

One training caveat: Ridge emitted numerical warnings on this feature set during
full training. The tree models completed normally and are the serious models we
care about.

## Results

All model metrics below are from the held-out test split. Lower is better for
MAE/RMSE/MAPE/Brier; higher is better for R2/accuracy.

| Target | Best test model | Key result |
|---|---|---:|
| `cost_per_record` | XGBoost | MAE 0.000426, R2 0.8290 |
| `llm_call_duration_secs` | XGBoost | MAE 0.6786 sec, R2 0.4846 |
| `output_text_tokens` | XGBoost | MAE 40.52 tokens, R2 0.6855 |
| `quality_correctness` | XGBoost | MAE 0.2814, R2 0.0414 |
| `selectivity_label` | XGBoost by Brier | Brier 0.2443 |

Cost per record:

| Model | MAE | RMSE | R2 | MAPE |
|---|---:|---:|---:|---:|
| op/model mean | 0.000968 | 0.001336 | 0.4919 | 0.5701 |
| ridge | 0.000628 | 0.000965 | 0.7352 | 0.4740 |
| sklearn hist | 0.000443 | 0.000806 | 0.8152 | 0.2001 |
| LightGBM | 0.000436 | 0.000833 | 0.8025 | 0.1740 |
| XGBoost | 0.000426 | 0.000775 | 0.8290 | 0.1883 |

LLM call duration:

| Model | MAE sec | RMSE sec | R2 | MAPE |
|---|---:|---:|---:|---:|
| op/model mean | 0.8179 | 1.8949 | 0.3362 | 0.4047 |
| ridge | 0.7999 | 1.9247 | 0.3152 | 0.3953 |
| sklearn hist | 0.7295 | 1.7737 | 0.4184 | 0.3294 |
| LightGBM | 0.7259 | 1.7297 | 0.4469 | 0.3304 |
| XGBoost | 0.6786 | 1.6698 | 0.4846 | 0.3037 |

Output text tokens:

| Model | MAE tokens | RMSE tokens | R2 | MAPE |
|---|---:|---:|---:|---:|
| op/model mean | 54.93 | 101.63 | 0.4582 | 0.6955 |
| ridge | 52.84 | 104.40 | 0.4283 | 0.6600 |
| sklearn hist | 41.04 | 78.32 | 0.6782 | 0.4960 |
| LightGBM | 42.64 | 78.69 | 0.6752 | 0.5111 |
| XGBoost | 40.52 | 77.44 | 0.6855 | 0.4889 |

Quality correctness:

| Model | MAE | RMSE | R2 | Calibration ECE |
|---|---:|---:|---:|---:|
| op/model mean | 0.3177 | 0.3956 | 0.0158 | 0.0491 |
| ridge | 0.3025 | 0.4176 | -0.0965 | 0.0979 |
| sklearn hist | 0.2913 | 0.4123 | -0.0689 | 0.1017 |
| LightGBM | 0.2952 | 0.4125 | -0.0703 | 0.1130 |
| XGBoost | 0.2814 | 0.3904 | 0.0414 | 0.0917 |

Filter selectivity:

| Model | Accuracy | Brier |
|---|---:|---:|
| op/model mean | 0.5435 | 0.2655 |
| sklearn hist | 0.6937 | 0.2626 |
| LightGBM | 0.6156 | 0.3067 |
| XGBoost | 0.6757 | 0.2443 |

Offline optimizer replay:

The replay benchmark compares `naive`, `op_model_mean`, and `xgboost` on the
held-out clean data. Each held-out task group is treated as a choice set over
available physical operator/model candidates. The estimator selects one
candidate under `min_cost`, `min_latency`, or `max_quality`; the benchmark then
replays the recorded ground-truth metrics for the selected candidate.

The benchmark wrote 666 decision rows covering 74 held-out task groups and 3
policies.

| Estimator | Policy | Avg actual cost | Avg actual latency | Avg actual quality | Cost delta vs naive | Latency delta vs naive | Quality delta vs naive |
|---|---|---:|---:|---:|---:|---:|---:|
| naive | min_cost | 0.000656 | 0.9584 | 0.7424 | 0.000000 | 0.0000 | 0.0000 |
| op_model_mean | min_cost | 0.000560 | 1.0015 | 0.7289 | -0.000096 | 0.0430 | -0.0135 |
| XGBoost | min_cost | 0.000444 | 0.9350 | 0.7390 | -0.000213 | -0.0235 | -0.0034 |
| naive | min_latency | 0.000656 | 0.9584 | 0.7424 | 0.000000 | 0.0000 | 0.0000 |
| op_model_mean | min_latency | 0.000647 | 0.9458 | 0.7424 | -0.000009 | -0.0126 | 0.0000 |
| XGBoost | min_latency | 0.000522 | 0.8878 | 0.7188 | -0.000135 | -0.0706 | -0.0236 |
| naive | max_quality | 0.000656 | 0.9584 | 0.7424 | 0.000000 | 0.0000 | 0.0000 |
| op_model_mean | max_quality | 0.002279 | 3.0220 | 0.7541 | 0.001622 | 2.0635 | 0.0117 |
| XGBoost | max_quality | 0.001660 | 1.8424 | 0.7565 | 0.001003 | 0.8840 | 0.0141 |

Interpretation:

- XGBoost is the strongest all-around trained model on direct test metrics.
- In replay, XGBoost improves actual cost and latency under `min_cost` and
  `min_latency`, with a small quality tradeoff.
- The `max_quality` policy does increase replayed quality slightly, but it pays
  substantially more cost and latency.
- Quality prediction remains the weakest direct target. More data or richer
  features would matter more here than swapping tree libraries.

## Palimpzest Integration Status

The upstream Palimpzest package is kept mostly generic. The project-specific
learned estimator now lives in `learned_cost_model.integration` as
`XGBoostOperatorCostModel`.

Palimpzest changes are intentionally minimal:

- `QueryProcessorConfig` accepts an injected `cost_model`.
- `QueryProcessorFactory` passes that custom cost model into the optimizer.
- Optimizer cleanup preserves injected custom cost models.
- The sample-based estimator remains the default when no custom model is supplied.

`XGBoostOperatorCostModel` loads the trained XGBoost artifacts and maps aggregate
operator/model predictions into Palimpzest's `OperatorCostEstimates` interface.
Unsupported learned operator/model combinations fail loudly. Non-learned
operators such as scans continue to use Palimpzest's naive estimates.
