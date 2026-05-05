"""Train learned cost-model predictors from cleaned operator execution data."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from learned_cost_model.paths import (
    CLEAN_TRAINING_DATA,
    LEARNED_PRIOR_STATS_JSON,
    METRICS_JSON,
    MODEL_CARDS_MD,
    MODEL_DIR,
    PREP_REPORT,
    RAW_ENTRIES,
    RAW_TRAINING_DATA,
    REPORT_DIR,
    repo_relative,
)
from learned_cost_model.prepare import prepare_clean_data


REGRESSION_TARGETS = {
    "cost_per_record": {"transform": "log1p", "clip": (0.0, None)},
    "llm_call_duration_secs": {"transform": "log1p", "clip": (0.0, None)},
    "output_text_tokens": {"transform": "log1p", "clip": (0.0, None)},
    "quality_correctness": {"transform": None, "clip": (0.0, 1.0)},
}

NUMERIC_FEATURE_COLUMNS = [
    "input_text_tokens",
    "input_text_tokens_log1p",
    "source_text_chars",
    "source_text_words",
    "source_text_lines",
    "question_chars",
    "question_words",
    "title_chars",
    "qas_id_chars",
    "is_convert_op",
    "is_filter_op",
    "is_cascade_op",
    "is_stemmed_op",
    "is_llm_op",
]

CATEGORICAL_FEATURE_COLUMNS = [
    "physical_op_type",
    "model",
    "document",
    "op_family",
    "qas_category",
]

LEAKAGE_COLUMNS = {
    "answer",
    "gold_answers_json",
    "source_text",
    "question",
    "passed_operator",
    "passed_operator_bool",
    "is_impossible",
    "entry_is_impossible",
    "quality",
    "quality_original",
    "quality_strict",
    "quality_correctness",
    "selectivity_label",
    "cost_per_record",
    "time_per_record",
    "llm_call_duration_secs",
    "output_text_tokens",
}

ALL_MODEL_NAMES = {"op_model_mean", "ridge", "sklearn_hist", "lightgbm", "xgboost"}


def _require_sklearn() -> dict[str, Any]:
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        from sklearn.linear_model import Ridge
        from sklearn.metrics import brier_score_loss
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
    except ImportError as exc:
        raise RuntimeError("Training requires scikit-learn in the project environment.") from exc

    return {
        "ColumnTransformer": ColumnTransformer,
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier,
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
        "Ridge": Ridge,
        "brier_score_loss": brier_score_loss,
        "Pipeline": Pipeline,
        "OneHotEncoder": OneHotEncoder,
        "StandardScaler": StandardScaler,
    }


def _require_lightgbm() -> dict[str, Any]:
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor
    except Exception as exc:
        raise RuntimeError("Training requested LightGBM, but lightgbm could not be imported.") from exc
    return {"LGBMClassifier": LGBMClassifier, "LGBMRegressor": LGBMRegressor}


def _require_xgboost() -> dict[str, Any]:
    try:
        from xgboost import XGBClassifier, XGBRegressor
    except Exception as exc:
        raise RuntimeError("Training requested XGBoost, but xgboost could not be imported.") from exc
    return {"XGBClassifier": XGBClassifier, "XGBRegressor": XGBRegressor}


@dataclass
class GroupMeanRegressor:
    group_columns: tuple[str, ...] = ("physical_op_type", "model")
    global_mean: float = 0.0
    group_means: dict[tuple[str, ...], float] | None = None

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> "GroupMeanRegressor":
        frame = x[list(self.group_columns)].astype(str).copy()
        frame["_target"] = y
        self.global_mean = float(np.mean(y))
        self.group_means = {
            tuple(key if isinstance(key, tuple) else (key,)): float(group["_target"].mean())
            for key, group in frame.groupby(list(self.group_columns), dropna=False)
        }
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        if self.group_means is None:
            raise RuntimeError("GroupMeanRegressor has not been fit.")
        preds = []
        for row in x[list(self.group_columns)].astype(str).itertuples(index=False, name=None):
            preds.append(self.group_means.get(tuple(row), self.global_mean))
        return np.asarray(preds, dtype=float)


@dataclass
class GroupMeanClassifier(GroupMeanRegressor):
    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        positive_probs = np.clip(GroupMeanRegressor.predict(self, x), 0.0, 1.0)
        return np.vstack([1.0 - positive_probs, positive_probs]).T

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return (GroupMeanRegressor.predict(self, x) >= 0.5).astype(int)


def build_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = [col for col in NUMERIC_FEATURE_COLUMNS if col in df.columns and col not in LEAKAGE_COLUMNS]
    categorical = [col for col in CATEGORICAL_FEATURE_COLUMNS if col in df.columns and col not in LEAKAGE_COLUMNS]
    return numeric, categorical


def _make_preprocessor(df: pd.DataFrame) -> Any:
    sk = _require_sklearn()
    numeric, categorical = build_feature_columns(df)
    return sk["ColumnTransformer"](
        transformers=[
            ("num", sk["StandardScaler"](), numeric),
            ("cat", sk["OneHotEncoder"](handle_unknown="ignore", sparse_output=False), categorical),
        ],
        remainder="drop",
    )


def _pipeline(df: pd.DataFrame, estimator: Any) -> Any:
    sk = _require_sklearn()
    return sk["Pipeline"]([("features", _make_preprocessor(df)), ("model", estimator)])


def _available_regressors(df: pd.DataFrame, quick: bool, requested: set[str]) -> dict[str, Any]:
    sk = _require_sklearn()
    regressors: dict[str, Any] = {}
    if "op_model_mean" in requested:
        regressors["op_model_mean"] = GroupMeanRegressor()
    if "ridge" in requested:
        regressors["ridge"] = _pipeline(df, sk["Ridge"](alpha=1.0, solver="lsqr"))
    if "sklearn_hist" in requested:
        regressors["sklearn_hist"] = _pipeline(
            df,
            sk["HistGradientBoostingRegressor"](
                max_iter=30 if quick else 180,
                learning_rate=0.06,
                l2_regularization=0.01,
                random_state=42,
            ),
        )
    if "lightgbm" in requested:
        lightgbm = _require_lightgbm()
        regressors["lightgbm"] = _pipeline(
            df,
            lightgbm["LGBMRegressor"](
                n_estimators=40 if quick else 240,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=5,
                random_state=42,
                n_jobs=1,
                verbose=-1,
            ),
        )
    if "xgboost" in requested:
        xgboost = _require_xgboost()
        regressors["xgboost"] = _pipeline(
            df,
            xgboost["XGBRegressor"](
                n_estimators=40 if quick else 220,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="reg:squarederror",
                random_state=42,
                n_jobs=1,
                verbosity=0,
            ),
        )
    return regressors


def _available_classifiers(df: pd.DataFrame, quick: bool, requested: set[str]) -> dict[str, Any]:
    sk = _require_sklearn()
    classifiers: dict[str, Any] = {}
    if "op_model_mean" in requested:
        classifiers["op_model_mean"] = GroupMeanClassifier()
    if "sklearn_hist" in requested:
        classifiers["sklearn_hist"] = _pipeline(
            df,
            sk["HistGradientBoostingClassifier"](
                max_iter=30 if quick else 160,
                learning_rate=0.06,
                l2_regularization=0.01,
                random_state=42,
            ),
        )
    if "lightgbm" in requested:
        lightgbm = _require_lightgbm()
        classifiers["lightgbm"] = _pipeline(
            df,
            lightgbm["LGBMClassifier"](
                n_estimators=40 if quick else 220,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=5,
                random_state=42,
                n_jobs=1,
                verbose=-1,
            ),
        )
    if "xgboost" in requested:
        xgboost = _require_xgboost()
        classifiers["xgboost"] = _pipeline(
            df,
            xgboost["XGBClassifier"](
                n_estimators=40 if quick else 200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=42,
                n_jobs=1,
                verbosity=0,
            ),
        )
    return classifiers


def _target_transform(values: pd.Series, transform: str | None) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="coerce").astype(float).to_numpy()
    if transform == "log1p":
        return np.log1p(np.maximum(numeric, 0.0))
    return numeric


def inverse_transform(values: np.ndarray, transform: str | None, clip: tuple[float | None, float | None]) -> np.ndarray:
    preds = np.expm1(values) if transform == "log1p" else np.asarray(values, dtype=float)
    lower, upper = clip
    if lower is not None:
        preds = np.maximum(preds, lower)
    if upper is not None:
        preds = np.minimum(preds, upper)
    return preds


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residual = y_true - y_pred
    denom = np.sum((y_true - np.mean(y_true)) ** 2)
    return {
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(math.sqrt(np.mean(residual**2))),
        "r2": float(1.0 - np.sum(residual**2) / denom) if denom else 0.0,
        "mape": float(np.mean(np.abs(residual) / np.maximum(np.abs(y_true), 1e-8))),
    }


def regression_calibration(y_true: np.ndarray, y_pred: np.ndarray, bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=False):
        mask = (y_pred >= lo) & (y_pred <= hi if hi == 1.0 else y_pred < hi)
        if np.any(mask):
            error += float(mask.mean() * abs(np.mean(y_pred[mask]) - np.mean(y_true[mask])))
    return error


def predict_regression_bundle(bundle: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    raw_pred = bundle["estimator"].predict(df)
    return inverse_transform(raw_pred, bundle["transform"], tuple(bundle["clip"]))


def _fit_regression_target(
    df: pd.DataFrame,
    target: str,
    models_dir: Path,
    quick: bool,
    requested_models: set[str],
) -> dict[str, Any]:
    spec = REGRESSION_TARGETS[target]
    target_df = df.dropna(subset=[target]).copy()
    train_df = target_df[target_df["split"] == "train"].copy()
    dev_df = target_df[target_df["split"] == "dev"].copy()
    test_df = target_df[target_df["split"] == "test"].copy()
    if train_df.empty or test_df.empty:
        raise RuntimeError(f"{target} has an empty train or test split.")

    model_metrics: dict[str, Any] = {}
    for model_name, estimator in _available_regressors(df, quick, requested_models).items():
        y_train = _target_transform(train_df[target], spec["transform"])
        estimator.fit(train_df, y_train)
        bundle = {
            "kind": "regression",
            "target": target,
            "model_name": model_name,
            "transform": spec["transform"],
            "clip": spec["clip"],
            "numeric_features": build_feature_columns(df)[0],
            "categorical_features": build_feature_columns(df)[1],
            "estimator": estimator,
        }

        split_metrics: dict[str, Any] = {}
        for split_name, split_df in [("dev", dev_df), ("test", test_df)]:
            y_true = pd.to_numeric(split_df[target], errors="coerce").astype(float).to_numpy()
            y_pred = predict_regression_bundle(bundle, split_df)
            split_metrics[split_name] = regression_metrics(y_true, y_pred)
            if target == "quality_correctness":
                split_metrics[split_name].pop("mape", None)
                split_metrics[split_name]["calibration_ece"] = regression_calibration(y_true, y_pred)

        dev_y = pd.to_numeric(dev_df[target], errors="coerce").astype(float).to_numpy()
        dev_pred = predict_regression_bundle(bundle, dev_df)
        bundle["conformal_abs_residual_q90"] = float(np.quantile(np.abs(dev_y - dev_pred), 0.9))

        model_path = models_dir / f"{target}__{model_name}.joblib"
        joblib.dump(bundle, model_path)
        model_metrics[model_name] = {"artifact": repo_relative(model_path), "metrics": split_metrics}

    return {"models": model_metrics}


def _fit_selectivity(df: pd.DataFrame, models_dir: Path, quick: bool, requested_models: set[str]) -> dict[str, Any]:
    sk = _require_sklearn()
    filter_df = df[(df["is_filter_op"] == 1) & df["selectivity_label"].notna()].copy()
    train_df = filter_df[filter_df["split"] == "train"].copy()
    dev_df = filter_df[filter_df["split"] == "dev"].copy()
    test_df = filter_df[filter_df["split"] == "test"].copy()
    if train_df.empty or test_df.empty:
        raise RuntimeError("selectivity has an empty train or test split.")
    if train_df["selectivity_label"].nunique() < 2:
        raise RuntimeError("selectivity training split has only one class.")

    model_metrics: dict[str, Any] = {}
    for model_name, estimator in _available_classifiers(df, quick, requested_models).items():
        y_train = train_df["selectivity_label"].astype(int).to_numpy()
        estimator.fit(train_df, y_train)
        bundle = {
            "kind": "classification",
            "target": "selectivity_label",
            "model_name": model_name,
            "numeric_features": build_feature_columns(df)[0],
            "categorical_features": build_feature_columns(df)[1],
            "estimator": estimator,
        }

        split_metrics: dict[str, Any] = {}
        for split_name, split_df in [("dev", dev_df), ("test", test_df)]:
            y_true = split_df["selectivity_label"].astype(int).to_numpy()
            proba = estimator.predict_proba(split_df)[:, 1]
            y_pred = (proba >= 0.5).astype(int)
            split_metrics[split_name] = {
                "accuracy": float(np.mean(y_true == y_pred)),
                "brier": float(sk["brier_score_loss"](y_true, np.clip(proba, 0.0, 1.0))),
            }

        model_path = models_dir / f"selectivity__{model_name}.joblib"
        joblib.dump(bundle, model_path)
        model_metrics[model_name] = {"artifact": repo_relative(model_path), "metrics": split_metrics}

    return {"models": model_metrics}


def learned_prior_stats(df: pd.DataFrame) -> dict[str, Any]:
    stats: dict[str, Any] = {"by_op_model": {}, "by_op": {}}
    for keys, group in df.groupby(["physical_op_type", "model"], dropna=False):
        op, model = map(str, keys)
        stats["by_op_model"][f"{op}::{model}"] = _aggregate_prior_row(group)
    for op, group in df.groupby("physical_op_type", dropna=False):
        stats["by_op"][str(op)] = _aggregate_prior_row(group)
    return stats


def _aggregate_prior_row(group: pd.DataFrame) -> dict[str, float]:
    filter_group = group[group["is_filter_op"] == 1]
    selectivity = 1.0 if filter_group.empty else float(filter_group["selectivity_label"].mean())
    return {
        "cost": float(pd.to_numeric(group["cost_per_record"], errors="coerce").mean()),
        "time": float(pd.to_numeric(group["llm_call_duration_secs"], errors="coerce").mean()),
        "quality": float(pd.to_numeric(group["quality_correctness"], errors="coerce").mean()),
        "selectivity": selectivity,
        "rows": int(len(group)),
    }


def write_model_cards(metrics: dict[str, Any], output_path: Path) -> None:
    lines = ["# Learned Cost Model Report", ""]
    data = metrics.get("data", {})
    lines.append("## Data")
    for key in ["input_rows", "clean_rows", "stale_rows_dropped", "quality_mean_original", "quality_mean_correctness"]:
        if key in data:
            lines.append(f"- {key}: {data[key]}")
    lines.append("")
    lines.append("## Models")
    for target, target_metrics in metrics.get("targets", {}).items():
        lines.append(f"### {target}")
        for model_name, model_info in target_metrics.get("models", {}).items():
            test_metrics = model_info.get("metrics", {}).get("test", {})
            rendered = ", ".join(f"{k}={v:.4g}" for k, v in test_metrics.items() if isinstance(v, (int, float)))
            lines.append(f"- {model_name}: {rendered}")
        lines.append("")
    output_path.write_text("\n".join(lines))


def _resolve_requested_models(model_names: list[str] | None) -> set[str]:
    requested = set(model_names or sorted(ALL_MODEL_NAMES))
    unknown = requested - ALL_MODEL_NAMES
    if unknown:
        raise ValueError(f"Unknown model families: {sorted(unknown)}")
    return requested


def train_all(
    clean_data_path: Path = CLEAN_TRAINING_DATA,
    models_dir: Path = MODEL_DIR,
    reports_dir: Path = REPORT_DIR,
    training_data_path: Path = RAW_TRAINING_DATA,
    entries_path: Path = RAW_ENTRIES,
    quick: bool = False,
    model_names: list[str] | None = None,
) -> dict[str, Any]:
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    prep_report: dict[str, Any] = {}
    if not clean_data_path.exists():
        _, prep_report = prepare_clean_data(
            training_data_path=training_data_path,
            entries_path=entries_path,
            output_path=clean_data_path,
            report_path=PREP_REPORT,
        )
    elif PREP_REPORT.exists():
        prep_report = json.loads(PREP_REPORT.read_text())

    df = pd.read_csv(clean_data_path)
    requested = _resolve_requested_models(model_names)
    metrics: dict[str, Any] = {
        "data": prep_report or {"clean_rows": int(len(df))},
        "feature_columns": {
            "numeric": build_feature_columns(df)[0],
            "categorical": build_feature_columns(df)[1],
            "excluded_leakage_columns": sorted(LEAKAGE_COLUMNS),
        },
        "model_families": sorted(requested),
        "targets": {},
    }

    for target in REGRESSION_TARGETS:
        metrics["targets"][target] = _fit_regression_target(df, target, models_dir, quick, requested)
    metrics["targets"]["selectivity"] = _fit_selectivity(df, models_dir, quick, requested)

    prior_stats = learned_prior_stats(df)
    learned_prior_path = reports_dir / LEARNED_PRIOR_STATS_JSON.name
    learned_prior_path.write_text(json.dumps(prior_stats, indent=2, sort_keys=True))
    metrics["learned_prior_stats"] = repo_relative(learned_prior_path)

    metrics_path = reports_dir / METRICS_JSON.name
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True))
    write_model_cards(metrics, reports_dir / MODEL_CARDS_MD.name)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train learned cost-model predictors.")
    parser.add_argument("--clean-data", type=Path, default=CLEAN_TRAINING_DATA)
    parser.add_argument("--training-data", type=Path, default=RAW_TRAINING_DATA)
    parser.add_argument("--entries", type=Path, default=RAW_ENTRIES)
    parser.add_argument("--models-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--quick", action="store_true", help="Use fewer trees for smoke tests.")
    parser.add_argument("--models", nargs="+", default=None, help="Subset: op_model_mean ridge sklearn_hist lightgbm xgboost.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = train_all(
        clean_data_path=args.clean_data,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        training_data_path=args.training_data,
        entries_path=args.entries,
        quick=args.quick,
        model_names=args.models,
    )
    print(json.dumps({"metrics": repo_relative(args.reports_dir / METRICS_JSON.name), "targets": list(metrics["targets"])}, indent=2))


if __name__ == "__main__":
    main()

