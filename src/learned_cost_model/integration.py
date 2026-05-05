"""Palimpzest integration for the trained learned cost model."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from learned_cost_model.paths import CLEAN_TRAINING_DATA, MODEL_DIR
from learned_cost_model.train import predict_regression_bundle
from palimpzest.core.models import OperatorCostEstimates, PlanCost
from palimpzest.query.operators.join import JoinOp
from palimpzest.query.operators.physical import PhysicalOperator
from palimpzest.query.operators.scan import ScanPhysicalOp
from palimpzest.query.optimizer.cost_model import BaseCostModel, SampleBasedCostModel


SUPPORTED_OPERATOR_NAMES = {
    "LLMConvertBonded",
    "StemmedConvertBonded",
    "CascadeConvertBonded",
    "LLMFilter",
    "StemmedFilter",
    "CascadeFilter",
}

REQUIRED_XGBOOST_ARTIFACTS = {
    "cost": "cost_per_record__xgboost.joblib",
    "time": "llm_call_duration_secs__xgboost.joblib",
    "quality": "quality_correctness__xgboost.joblib",
    "selectivity": "selectivity__xgboost.joblib",
}


@dataclass(frozen=True)
class LearnedOperatorEstimate:
    cost_per_record: float
    time_per_record: float
    quality: float
    selectivity: float


def normalize_model_name(model_name: str | None) -> str | None:
    """Map Palimpzest model identifiers to the short names in training data."""
    if model_name is None:
        return None
    normalized = str(model_name)
    if "->" in normalized:
        normalized = normalized.split("->")[-1]
    if "/" in normalized:
        normalized = normalized.rsplit("/", 1)[-1]
    return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", normalized)


class XGBoostOperatorCostModel(BaseCostModel):
    """Cost model that exposes trained XGBoost aggregate predictions to Palimpzest."""

    def __init__(
        self,
        clean_data_path: Path = CLEAN_TRAINING_DATA,
        models_dir: Path = MODEL_DIR,
    ):
        self.clean_data_path = clean_data_path
        self.models_dir = models_dir
        self.naive_cost_model = SampleBasedCostModel()
        self.bundles = self._load_bundles(models_dir)
        self.operator_model_estimates = self._precompute_estimates(pd.read_csv(clean_data_path))

    def get_costed_full_op_ids(self):
        return None

    def _load_bundles(self, models_dir: Path) -> dict[str, dict[str, Any]]:
        bundles: dict[str, dict[str, Any]] = {}
        missing = []
        for key, filename in REQUIRED_XGBOOST_ARTIFACTS.items():
            path = models_dir / filename
            if not path.exists():
                missing.append(str(path))
                continue
            bundles[key] = joblib.load(path)
        if missing:
            raise FileNotFoundError(f"Missing required XGBoost model artifacts: {missing}")
        return bundles

    def _precompute_estimates(self, clean_df: pd.DataFrame) -> dict[tuple[str, str], LearnedOperatorEstimate]:
        estimates: dict[tuple[str, str], LearnedOperatorEstimate] = {}
        for (op_name, model_name), group in clean_df.groupby(["physical_op_type", "model"], dropna=False):
            cost = float(np.mean(predict_regression_bundle(self.bundles["cost"], group)))
            time = float(np.mean(predict_regression_bundle(self.bundles["time"], group)))
            quality = float(np.mean(predict_regression_bundle(self.bundles["quality"], group)))
            if "Filter" in str(op_name):
                selectivity = float(np.mean(self.bundles["selectivity"]["estimator"].predict_proba(group)[:, 1]))
            else:
                selectivity = 1.0
            estimates[(str(op_name), str(model_name))] = LearnedOperatorEstimate(
                cost_per_record=cost,
                time_per_record=time,
                quality=quality,
                selectivity=selectivity,
            )
        return estimates

    def _estimate_for_operator(self, operator: PhysicalOperator) -> LearnedOperatorEstimate:
        op_name = operator.op_name()
        model_name = normalize_model_name(operator.get_model_name())
        if model_name is None:
            raise ValueError(f"Supported learned operator has no model name: {operator}")
        key = (op_name, model_name)
        if key not in self.operator_model_estimates:
            raise KeyError(f"No XGBoost estimate for operator/model {key}")
        return self.operator_model_estimates[key]

    def __call__(
        self,
        operator: PhysicalOperator,
        source_op_estimates: OperatorCostEstimates | None = None,
        right_source_op_estimates: OperatorCostEstimates | None = None,
    ) -> PlanCost:
        if operator.op_name() not in SUPPORTED_OPERATOR_NAMES:
            return self.naive_cost_model(operator, source_op_estimates, right_source_op_estimates)
        if isinstance(operator, ScanPhysicalOp):
            return self.naive_cost_model(operator, source_op_estimates, right_source_op_estimates)
        if source_op_estimates is None:
            raise ValueError(f"Learned cost model needs source estimates for {operator.op_name()}")

        estimate = self._estimate_for_operator(operator)
        est_input_cardinality = (
            source_op_estimates.cardinality * right_source_op_estimates.cardinality
            if isinstance(operator, JoinOp)
            else source_op_estimates.cardinality
        )
        op_estimates = OperatorCostEstimates(
            cardinality=estimate.selectivity * est_input_cardinality,
            time_per_record=estimate.time_per_record,
            cost_per_record=estimate.cost_per_record,
            quality=estimate.quality,
        )
        return PlanCost(
            cost=op_estimates.cost_per_record * est_input_cardinality,
            time=op_estimates.time_per_record * est_input_cardinality,
            quality=op_estimates.quality,
            op_estimates=op_estimates,
        )

