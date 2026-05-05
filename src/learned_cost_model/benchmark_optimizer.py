"""Offline replay benchmark for learned operator/model choices.

The benchmark treats each held-out question/operator-family group as a small
choice set. Each estimator scores the same candidate physical operators and
models, selects one under a simple policy, and then replays the recorded ground
truth metrics for that selected candidate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from learned_cost_model.paths import CLEAN_TRAINING_DATA, MODEL_DIR, OPTIMIZER_BENCHMARK_CSV, REPORT_DIR, repo_relative
from learned_cost_model.train import predict_regression_bundle


TASK_KEY_COLUMNS = ["document", "title", "qas_id", "is_filter_op"]
CHOICE_COLUMNS = ["physical_op_type", "model"]
REQUIRED_COLUMNS = {
    *TASK_KEY_COLUMNS,
    *CHOICE_COLUMNS,
    "split",
    "cost_per_record",
    "llm_call_duration_secs",
    "quality_correctness",
    "selectivity_label",
}
REGRESSION_TARGETS = {
    "cost": ("cost_per_record", "predicted_cost_per_record"),
    "latency": ("llm_call_duration_secs", "predicted_latency_secs"),
    "quality": ("quality_correctness", "predicted_quality_correctness"),
}
POLICIES = {
    "min_cost": ("predicted_cost_per_record", True),
    "min_latency": ("predicted_latency_secs", True),
    "max_quality": ("predicted_quality_correctness", False),
}


def _validate_clean_data(df: pd.DataFrame) -> None:
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"Clean training data is missing required benchmark columns: {missing}")
    if df[df["split"] == "train"].empty or df[df["split"] == "test"].empty:
        raise ValueError("Benchmark requires non-empty train and test splits.")


def _load_bundle(models_dir: Path, target: str, estimator: str) -> dict[str, Any]:
    path = models_dir / f"{target}__{estimator}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Missing required benchmark model artifact: {path}")
    return joblib.load(path)


def _predict_from_bundles(df: pd.DataFrame, models_dir: Path, estimator: str) -> pd.DataFrame:
    predictions = pd.DataFrame(index=df.index)
    for _, (target_column, output_column) in REGRESSION_TARGETS.items():
        bundle = _load_bundle(models_dir, target_column, estimator)
        predictions[output_column] = predict_regression_bundle(bundle, df)

    selectivity_bundle = _load_bundle(models_dir, "selectivity", estimator)
    filter_mask = df["is_filter_op"].astype(int) == 1
    predictions["predicted_selectivity"] = 1.0
    if filter_mask.any():
        predictions.loc[filter_mask, "predicted_selectivity"] = selectivity_bundle["estimator"].predict_proba(df[filter_mask])[:, 1]
    return predictions


def _predict_naive(df: pd.DataFrame) -> pd.DataFrame:
    train_df = df[df["split"] == "train"].copy()
    filter_train_df = train_df[train_df["is_filter_op"].astype(int) == 1]
    predictions = pd.DataFrame(index=df.index)
    predictions["predicted_cost_per_record"] = float(train_df["cost_per_record"].mean())
    predictions["predicted_latency_secs"] = float(train_df["llm_call_duration_secs"].mean())
    predictions["predicted_quality_correctness"] = float(train_df["quality_correctness"].mean())
    predictions["predicted_selectivity"] = 1.0
    if not filter_train_df.empty:
        filter_mask = df["is_filter_op"].astype(int) == 1
        predictions.loc[filter_mask, "predicted_selectivity"] = float(filter_train_df["selectivity_label"].mean())
    return predictions


def _score_candidates(df: pd.DataFrame, models_dir: Path, estimator: str) -> pd.DataFrame:
    if estimator == "naive":
        predictions = _predict_naive(df)
    elif estimator in {"op_model_mean", "xgboost"}:
        predictions = _predict_from_bundles(df, models_dir, estimator)
    else:
        raise ValueError(f"Unsupported optimizer benchmark estimator: {estimator}")
    scored = df.copy()
    for column in predictions.columns:
        scored[column] = predictions[column].to_numpy()
    return scored


def _select_candidate(group: pd.DataFrame, policy: str) -> pd.Series:
    score_column, ascending = POLICIES[policy]
    sorted_group = group.sort_values(
        by=[score_column, *CHOICE_COLUMNS],
        ascending=[ascending, True, True],
        kind="mergesort",
    )
    return sorted_group.iloc[0]


def _actual_task_best(group: pd.DataFrame) -> dict[str, str]:
    return {
        "actual_best_cost_choice": _choice_label(group.loc[group["cost_per_record"].idxmin()]),
        "actual_best_latency_choice": _choice_label(group.loc[group["llm_call_duration_secs"].idxmin()]),
        "actual_best_quality_choice": _choice_label(group.loc[group["quality_correctness"].idxmax()]),
    }


def _choice_label(row: pd.Series) -> str:
    return f"{row['physical_op_type']}::{row['model']}"


def _decision_rows(scored_df: pd.DataFrame, estimator: str, policies: list[str]) -> list[dict[str, Any]]:
    test_df = scored_df[scored_df["split"] == "test"].copy()
    rows: list[dict[str, Any]] = []
    grouped = test_df.groupby(TASK_KEY_COLUMNS, dropna=False, sort=True)
    for task_key, group in grouped:
        if len(group[CHOICE_COLUMNS].drop_duplicates()) < 2:
            continue
        task_values = dict(zip(TASK_KEY_COLUMNS, task_key, strict=True))
        task_values["task_type"] = "filter" if int(task_values["is_filter_op"]) == 1 else "convert"
        task_values.update(_actual_task_best(group))
        for policy in policies:
            selected = _select_candidate(group, policy)
            rows.append(
                {
                    "estimator": estimator,
                    "policy": policy,
                    **task_values,
                    "candidate_count": int(len(group)),
                    "selected_operator": selected["physical_op_type"],
                    "selected_model": selected["model"],
                    "selected_choice": _choice_label(selected),
                    "predicted_cost_per_record": float(selected["predicted_cost_per_record"]),
                    "predicted_latency_secs": float(selected["predicted_latency_secs"]),
                    "predicted_quality_correctness": float(selected["predicted_quality_correctness"]),
                    "predicted_selectivity": float(selected["predicted_selectivity"]),
                    "actual_cost_per_record": float(selected["cost_per_record"]),
                    "actual_latency_secs": float(selected["llm_call_duration_secs"]),
                    "actual_quality_correctness": float(selected["quality_correctness"]),
                    "actual_selectivity": float(selected["selectivity_label"]),
                }
            )
    return rows


def _add_baseline_deltas(results: pd.DataFrame, baseline: str = "naive") -> pd.DataFrame:
    key_columns = [*TASK_KEY_COLUMNS, "policy"]
    baseline_rows = results[results["estimator"] == baseline][
        [*key_columns, "actual_cost_per_record", "actual_latency_secs", "actual_quality_correctness", "actual_selectivity"]
    ].rename(
        columns={
            "actual_cost_per_record": "baseline_cost_per_record",
            "actual_latency_secs": "baseline_latency_secs",
            "actual_quality_correctness": "baseline_quality_correctness",
            "actual_selectivity": "baseline_selectivity",
        }
    )
    merged = results.merge(baseline_rows, on=key_columns, how="left", validate="many_to_one")
    merged["cost_delta_vs_naive"] = merged["actual_cost_per_record"] - merged["baseline_cost_per_record"]
    merged["latency_delta_vs_naive"] = merged["actual_latency_secs"] - merged["baseline_latency_secs"]
    merged["quality_delta_vs_naive"] = merged["actual_quality_correctness"] - merged["baseline_quality_correctness"]
    merged["selectivity_delta_vs_naive"] = merged["actual_selectivity"] - merged["baseline_selectivity"]
    return merged.drop(
        columns=[
            "baseline_cost_per_record",
            "baseline_latency_secs",
            "baseline_quality_correctness",
            "baseline_selectivity",
        ]
    )


def run_optimizer_benchmark(
    clean_data_path: Path = CLEAN_TRAINING_DATA,
    models_dir: Path = MODEL_DIR,
    output_path: Path = OPTIMIZER_BENCHMARK_CSV,
    estimators: list[str] | None = None,
    policies: list[str] | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(clean_data_path)
    _validate_clean_data(df)
    selected_estimators = estimators or ["naive", "op_model_mean", "xgboost"]
    selected_policies = policies or list(POLICIES)
    unknown_policies = sorted(set(selected_policies) - set(POLICIES))
    if unknown_policies:
        raise ValueError(f"Unsupported benchmark policies: {unknown_policies}")

    rows: list[dict[str, Any]] = []
    for estimator in selected_estimators:
        scored = _score_candidates(df, models_dir, estimator)
        rows.extend(_decision_rows(scored, estimator, selected_policies))
    if not rows:
        raise RuntimeError("Optimizer benchmark produced no replayable held-out decision rows.")

    results = _add_baseline_deltas(pd.DataFrame(rows))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    return results


def _summary(results: pd.DataFrame, output_path: Path) -> dict[str, Any]:
    grouped = (
        results.groupby(["estimator", "policy"], dropna=False)
        .agg(
            decisions=("selected_choice", "size"),
            avg_actual_cost=("actual_cost_per_record", "mean"),
            avg_actual_latency=("actual_latency_secs", "mean"),
            avg_actual_quality=("actual_quality_correctness", "mean"),
            avg_cost_delta_vs_naive=("cost_delta_vs_naive", "mean"),
            avg_latency_delta_vs_naive=("latency_delta_vs_naive", "mean"),
            avg_quality_delta_vs_naive=("quality_delta_vs_naive", "mean"),
        )
        .reset_index()
    )
    return {
        "output": repo_relative(output_path),
        "rows": int(len(results)),
        "summary": grouped.to_dict(orient="records"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an offline optimizer replay benchmark.")
    parser.add_argument("--clean-data", type=Path, default=CLEAN_TRAINING_DATA)
    parser.add_argument("--models-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--output", type=Path, default=OPTIMIZER_BENCHMARK_CSV)
    parser.add_argument("--estimators", nargs="+", default=None, help="Subset: naive op_model_mean xgboost.")
    parser.add_argument("--policies", nargs="+", default=None, help=f"Subset: {' '.join(POLICIES)}.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_optimizer_benchmark(
        clean_data_path=args.clean_data,
        models_dir=args.models_dir,
        output_path=args.output,
        estimators=args.estimators,
        policies=args.policies,
    )
    print(json.dumps(_summary(results, args.output), indent=2))


if __name__ == "__main__":
    main()
