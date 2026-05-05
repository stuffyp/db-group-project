"""Audit generated learned cost-model data, reports, and artifacts."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from learned_cost_model.paths import (
    AUDIT_REPORT_JSON,
    AUDIT_REPORT_MD,
    CLEAN_TRAINING_DATA,
    METRICS_JSON,
    MODEL_CARDS_MD,
    MODEL_PERFORMANCE_CSV,
    PROJECT_ROOT,
    RAW_ENTRIES,
    REPORT_DIR,
)
from learned_cost_model.prepare import load_entries
from learned_cost_model.reporting import metrics_to_performance_df
from learned_cost_model.train import LEAKAGE_COLUMNS


@dataclass
class AuditCheck:
    name: str
    passed: bool
    detail: str


def _artifact_path(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _iter_strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_strings(item)


def run_audit(
    clean_data_path: Path = CLEAN_TRAINING_DATA,
    entries_path: Path = RAW_ENTRIES,
    metrics_path: Path = METRICS_JSON,
    performance_csv_path: Path = MODEL_PERFORMANCE_CSV,
    model_cards_path: Path = MODEL_CARDS_MD,
    output_json_path: Path = AUDIT_REPORT_JSON,
    output_md_path: Path = AUDIT_REPORT_MD,
) -> list[AuditCheck]:
    checks: list[AuditCheck] = []

    clean_df = pd.read_csv(clean_data_path)
    entries = load_entries(entries_path)
    metrics = json.loads(metrics_path.read_text())
    performance_df = pd.read_csv(performance_csv_path)
    model_cards = model_cards_path.read_text()

    max_splits_per_title = int(clean_df.groupby("title")["split"].nunique().max())
    checks.append(AuditCheck("title_split_leakage", max_splits_per_title == 1, f"max_splits_per_title={max_splits_per_title}"))

    entry_keys = set(entries.keys())
    clean_keys = set(zip(clean_df["document"], clean_df["qas_id"], strict=False))
    stale_clean_rows = clean_keys - entry_keys
    checks.append(AuditCheck("no_stale_clean_rows", not stale_clean_rows, f"stale_clean_key_count={len(stale_clean_rows)}"))

    feature_columns = set(metrics.get("feature_columns", {}).get("numeric", []))
    feature_columns.update(metrics.get("feature_columns", {}).get("categorical", []))
    leaked_features = sorted(feature_columns & LEAKAGE_COLUMNS)
    checks.append(AuditCheck("no_feature_leakage", not leaked_features, f"leaked_features={leaked_features}"))

    absolute_strings = [
        text
        for text in _iter_strings(metrics)
        if text.startswith(str(PROJECT_ROOT)) or text.startswith("/Users/")
    ]
    checks.append(AuditCheck("no_absolute_local_paths_in_metrics", not absolute_strings, f"absolute_path_count={len(absolute_strings)}"))

    missing_artifacts: list[str] = []
    for target_metrics in metrics.get("targets", {}).values():
        for model_info in target_metrics.get("models", {}).values():
            artifact = model_info.get("artifact")
            if artifact and not _artifact_path(artifact).exists():
                missing_artifacts.append(artifact)
    checks.append(AuditCheck("model_artifacts_exist", not missing_artifacts, f"missing_artifacts={missing_artifacts[:5]}"))

    expected_perf = metrics_to_performance_df(metrics)
    comparable_cols = ["target", "model", "split", "primary_metric", "artifact", "is_best_for_target"]
    key_cols = ["target", "model", "split"]
    expected_key = expected_perf[comparable_cols].sort_values(key_cols).reset_index(drop=True)
    actual_key = performance_df[comparable_cols].sort_values(key_cols).reset_index(drop=True)
    non_metric_cols = [col for col in comparable_cols if col != "primary_metric"]
    non_metric_match = expected_key[non_metric_cols].astype(str).equals(actual_key[non_metric_cols].astype(str))
    primary_metric_delta = (
        pd.to_numeric(expected_key["primary_metric"], errors="coerce")
        - pd.to_numeric(actual_key["primary_metric"], errors="coerce")
    ).abs().max()
    reports_match = bool(non_metric_match and primary_metric_delta <= 1e-12)
    checks.append(
        AuditCheck(
            "performance_csv_matches_metrics",
            reports_match,
            f"rows={len(performance_df)}, max_primary_metric_delta={primary_metric_delta:.3g}",
        )
    )

    missing_card_targets = [target for target in metrics.get("targets", {}) if f"### {target}" not in model_cards]
    checks.append(AuditCheck("model_cards_cover_targets", not missing_card_targets, f"missing_targets={missing_card_targets}"))

    required_models = {"lightgbm", "xgboost"}
    missing_required: dict[str, list[str]] = {}
    for target, target_metrics in metrics.get("targets", {}).items():
        present = set(target_metrics.get("models", {}))
        missing = sorted(required_models - present)
        if missing:
            missing_required[target] = missing
    checks.append(AuditCheck("serious_models_present", not missing_required, f"missing_required={missing_required}"))

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps([asdict(check) for check in checks], indent=2, sort_keys=True))
    lines = ["# Learned Cost Model Audit", ""]
    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        lines.append(f"- {status} {check.name}: {check.detail}")
    output_md_path.write_text("\n".join(lines))
    return checks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit learned cost-model generated artifacts.")
    parser.add_argument("--clean-data", type=Path, default=CLEAN_TRAINING_DATA)
    parser.add_argument("--entries", type=Path, default=RAW_ENTRIES)
    parser.add_argument("--metrics", type=Path, default=METRICS_JSON)
    parser.add_argument("--performance-csv", type=Path, default=MODEL_PERFORMANCE_CSV)
    parser.add_argument("--model-cards", type=Path, default=MODEL_CARDS_MD)
    parser.add_argument("--output-json", type=Path, default=AUDIT_REPORT_JSON)
    parser.add_argument("--output-md", type=Path, default=AUDIT_REPORT_MD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checks = run_audit(
        clean_data_path=args.clean_data,
        entries_path=args.entries,
        metrics_path=args.metrics,
        performance_csv_path=args.performance_csv,
        model_cards_path=args.model_cards,
        output_json_path=args.output_json,
        output_md_path=args.output_md,
    )
    failed = [check for check in checks if not check.passed]
    print(json.dumps([asdict(check) for check in checks], indent=2, sort_keys=True))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
