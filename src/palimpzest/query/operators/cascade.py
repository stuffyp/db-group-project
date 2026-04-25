from __future__ import annotations

from typing import Any

from pydantic.fields import FieldInfo

from palimpzest.constants import Cardinality, PromptStrategy
from palimpzest.core.elements.records import DataRecord
from palimpzest.core.models import GenerationStats, OperatorCostEstimates
from palimpzest.query.generators.generators import Generator, get_json_from_answer
from palimpzest.query.operators.convert import LLMConvertBonded
from palimpzest.query.operators.filter import LLMFilter


class _CascadeMixin:
    def __init__(
            self,
            small_model,
            confidence_threshold: float = 0.8,
            *args,
            **kwargs,
    ):
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0")

        super().__init__(*args, **kwargs)
        self.small_model = small_model
        self.confidence_threshold = confidence_threshold

    def get_id_params(self):
        id_params = super().get_id_params()
        return {
            "small_model": self.small_model.value,
            "confidence_threshold": self.confidence_threshold,
            **id_params,
        }

    def get_op_params(self):
        op_params = super().get_op_params()
        return {
            "small_model": self.small_model,
            "confidence_threshold": self.confidence_threshold,
            **op_params,
        }

    def get_model_name(self):
        return f"{self.small_model.value}->{self.model.value}"

    def _get_naive_escalation_probability(self) -> float:
        # Heuristic only; sample-based execution data should quickly override this.
        return min(0.95, max(0.05, self.confidence_threshold - 0.45))

    def _combine_naive_cost_estimates(
            self,
            cheap_estimates: OperatorCostEstimates,
            expensive_estimates: OperatorCostEstimates,
    ) -> OperatorCostEstimates:
        escalation_probability = self._get_naive_escalation_probability()
        return OperatorCostEstimates(
            cardinality=cheap_estimates.cardinality,
            time_per_record=cheap_estimates.time_per_record + escalation_probability * expensive_estimates.time_per_record,
            cost_per_record=cheap_estimates.cost_per_record + escalation_probability * expensive_estimates.cost_per_record,
            quality=cheap_estimates.quality + escalation_probability * (
                        expensive_estimates.quality - cheap_estimates.quality),
        )

    def _extract_confidence(self, field_answers: dict[str, Any]) -> float:
        confidence = field_answers.pop("_confidence", 0.0)
        try:
            return float(confidence)
        except (TypeError, ValueError):
            return 0.0

    def _is_missing_answer(self, answer: Any) -> bool:
        return answer is None or (
                    isinstance(answer, list) and (len(answer) == 0 or all(item is None for item in answer)))


class CascadeConvertBonded(_CascadeMixin, LLMConvertBonded):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.small_generator = Generator(
            self.small_model,
            PromptStrategy.MAP_CASCADE,
            self.reasoning_effort,
            self.cardinality,
            self.desc,
            self.verbose,
        )

    def naive_cost_estimates(self, source_op_cost_estimates: OperatorCostEstimates) -> OperatorCostEstimates:
        large_model = self.model
        try:
            self.model = self.small_model
            cheap_estimates = super().naive_cost_estimates(source_op_cost_estimates)
        finally:
            self.model = large_model

        expensive_estimates = super().naive_cost_estimates(source_op_cost_estimates)
        return self._combine_naive_cost_estimates(cheap_estimates, expensive_estimates)

    def _parse_cascade_answer(self, completion_text: str) -> dict[str, list]:
        # MAP_CASCADE returns a single JSON dict; each field maps to either a scalar
        # (one output record) or a list (one output record per element). The framework's
        # _create_data_records_from_field_answers iterates field_answers[field][idx],
        # so we must always hand it a list — wrap scalars, pass lists through.
        answer = get_json_from_answer(completion_text, self.small_model, Cardinality.ONE_TO_ONE)
        confidence = answer.pop("confidence", 0.0)
        parsed_answer = {
            field_name: field_value if isinstance(field_value, list) else [field_value]
            for field_name, field_value in answer.items()
        }
        parsed_answer["_confidence"] = confidence
        return parsed_answer

    def _needs_fallback(self, field_answers: dict[str, list], fields: dict[str, FieldInfo], confidence: float) -> bool:
        missing_field = any(
            field_name not in field_answers or self._is_missing_answer(field_answers[field_name]) for field_name in
            fields
        )
        return missing_field or confidence < self.confidence_threshold

    def convert(self, candidate: DataRecord, fields: dict[str, FieldInfo]) -> tuple[dict[str, list], GenerationStats]:
        input_fields = self.get_input_fields()
        gen_kwargs = {"project_cols": input_fields, "output_schema": self.output_schema}

        field_answers, _, generation_stats, _ = self.small_generator(
            candidate,
            fields,
            parse_answer=self._parse_cascade_answer,
            **gen_kwargs,
        )
        confidence = self._extract_confidence(field_answers)

        if self._needs_fallback(field_answers, fields, confidence):
            fallback_answers, fallback_stats = super().convert(candidate, fields)
            return fallback_answers, generation_stats + fallback_stats

        return field_answers, generation_stats


class CascadeFilter(_CascadeMixin, LLMFilter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.small_generator = Generator(
            self.small_model,
            PromptStrategy.FILTER_CASCADE,
            self.reasoning_effort,
            Cardinality.ONE_TO_ONE,
            self.desc,
            self.verbose,
        )

    def naive_cost_estimates(self, source_op_cost_estimates: OperatorCostEstimates) -> OperatorCostEstimates:
        large_model = self.model
        try:
            self.model = self.small_model
            cheap_estimates = super().naive_cost_estimates(source_op_cost_estimates)
        finally:
            self.model = large_model

        expensive_estimates = super().naive_cost_estimates(source_op_cost_estimates)
        return self._combine_naive_cost_estimates(cheap_estimates, expensive_estimates)

    def _parse_cascade_answer(self, completion_text: str) -> dict[str, bool | float]:
        answer = get_json_from_answer(completion_text, self.small_model, Cardinality.ONE_TO_ONE)
        return {
            "passed_operator": bool(answer.get("passed_operator", False)),
            "_confidence": answer.get("confidence", 0.0),
        }

    def filter(self, candidate: DataRecord) -> tuple[dict[str, bool], GenerationStats]:
        input_fields = self.get_input_fields()
        fields = {
            "passed_operator": FieldInfo(annotation=bool, description="Whether the record passed the filter operation")}
        gen_kwargs = {"project_cols": input_fields, "filter_condition": self.filter_obj.filter_condition}

        field_answers, _, generation_stats, _ = self.small_generator(
            candidate,
            fields,
            parse_answer=self._parse_cascade_answer,
            **gen_kwargs,
        )
        confidence = self._extract_confidence(field_answers)

        if confidence < self.confidence_threshold:
            fallback_answers, fallback_stats = super().filter(candidate)
            return fallback_answers, generation_stats + fallback_stats

        return field_answers, generation_stats
