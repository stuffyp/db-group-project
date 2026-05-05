# Learned Cost Model

Project-owned training and evaluation code for the Palimpzest learned cost-model experiment.

Generated data, reports, and model weights are intentionally written under
`artifacts/learned_cost_model/` and git-ignored.

## Commands

```bash
python -m learned_cost_model.prepare
python -m learned_cost_model.train
python -m learned_cost_model.audit
python -m learned_cost_model.benchmark_optimizer
```

The full trainer requires `scikit-learn`, `lightgbm`, `xgboost`, and `joblib`
in the project-local `.venv`. Missing LightGBM or XGBoost dependencies fail the
run loudly.

## Outputs

- `artifacts/learned_cost_model/processed/training_data_clean.csv`
- `artifacts/learned_cost_model/reports/metrics.json`
- `artifacts/learned_cost_model/reports/model_performance.csv`
- `artifacts/learned_cost_model/reports/model_cards.md`
- `artifacts/learned_cost_model/reports/audit_report.json`
- `artifacts/learned_cost_model/reports/optimizer_benchmark.csv`
- `artifacts/learned_cost_model/models/*.joblib`

## Palimpzest Integration

`learned_cost_model.integration.XGBoostOperatorCostModel` loads trained XGBoost
artifacts and exposes aggregate operator/model estimates through Palimpzest's
`OperatorCostEstimates` interface. Palimpzest itself only receives a generic
injected cost model through `QueryProcessorConfig(cost_model=...)`.
