"""Report generation for learned cost-model training runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


METRIC_COLUMNS = [
    "mae",
    "rmse",
    "r2",
    "mape",
    "calibration_ece",
    "accuracy",
    "brier",
]


def primary_metric_for_target(target: str, row: dict[str, Any]) -> float | None:
    """Choose the metric used to mark the best model for each target."""
    if target == "selectivity":
        return row.get("brier")
    return row.get("mae")


def metrics_to_performance_df(metrics: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for target, target_metrics in metrics.get("targets", {}).items():
        for model_name, model_info in target_metrics.get("models", {}).items():
            artifact = model_info.get("artifact")
            for split, split_metrics in model_info.get("metrics", {}).items():
                row: dict[str, Any] = {
                    "target": target,
                    "model": model_name,
                    "split": split,
                    "primary_metric": None,
                    "artifact": artifact,
                    "is_best_for_target": False,
                }
                for metric in METRIC_COLUMNS:
                    row[metric] = split_metrics.get(metric)
                row["primary_metric"] = primary_metric_for_target(target, row)
                rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(
            columns=["target", "model", "split", "primary_metric", *METRIC_COLUMNS, "artifact", "is_best_for_target"]
        )

    test_df = df[(df["split"] == "test") & df["primary_metric"].notna()]
    for target, group in test_df.groupby("target"):
        best_idx = group["primary_metric"].astype(float).idxmin()
        df.loc[best_idx, "is_best_for_target"] = True
    return df[["target", "model", "split", "primary_metric", *METRIC_COLUMNS, "artifact", "is_best_for_target"]]


def write_model_performance_csv(metrics: dict[str, Any], output_path: Path) -> pd.DataFrame:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = metrics_to_performance_df(metrics)
    df.to_csv(output_path, index=False)
    return df


def _format_metric(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def write_model_cards(metrics: dict[str, Any], performance_df: pd.DataFrame, output_path: Path) -> None:
    """Write a concise Markdown report from the same dataframe as the CSV report."""
    lines = ["# Learned Cost Model Report", ""]
    data = metrics.get("data", {})
    lines.append("## Data")
    for key in [
        "input_rows",
        "clean_rows",
        "stale_rows_dropped",
        "unique_entries",
        "quality_mean_original",
        "quality_mean_strict",
        "quality_mean_correctness",
    ]:
        if key in data:
            lines.append(f"- {key}: {data[key]}")
    model_families = metrics.get("model_families")
    if model_families:
        lines.append(f"- model_families: {', '.join(model_families)}")

    lines.extend(["", "## Test Performance"])
    test_rows = performance_df[performance_df["split"] == "test"].copy()
    for target in sorted(test_rows["target"].unique()):
        lines.append(f"### {target}")
        target_rows = test_rows[test_rows["target"] == target].sort_values(["is_best_for_target", "model"], ascending=[False, True])
        for row in target_rows.to_dict("records"):
            metric_bits = [
                f"{metric}={_format_metric(row[metric])}"
                for metric in METRIC_COLUMNS
                if metric in row and row[metric] is not None and not pd.isna(row[metric])
            ]
            marker = " best" if row["is_best_for_target"] else ""
            lines.append(f"- {row['model']}{marker}: {', '.join(metric_bits)}")
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))

