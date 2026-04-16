from __future__ import annotations

import re
from typing import Any, get_args, get_origin

from pydantic.fields import FieldInfo

from palimpzest.core.elements.records import DataRecord
from palimpzest.core.models import GenerationStats, OperatorCostEstimates
from palimpzest.query.operators.convert import LLMConvertBonded
from palimpzest.query.operators.filter import LLMFilter

try:
    from nltk.stem import PorterStemmer as _PorterStemmer
except ImportError:  # pragma: no cover - exercised only when nltk is unavailable
    _PorterStemmer = None


class _FallbackStemmer:
    """
    Lightweight fallback used when nltk is not installed.

    This keeps the operator functional in minimal environments while still
    preferring NLTK's Porter stemmer when available.
    """

    SUFFIX_RULES = (
        ("ization", "ize"),
        ("ational", "ate"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("iveness", "ive"),
        ("tional", "tion"),
        ("biliti", "ble"),
        ("icate", "ic"),
        ("iciti", "ic"),
        ("ical", "ic"),
        ("ness", ""),
        ("ment", ""),
        ("ing", ""),
        ("edly", "e"),
        ("ed", ""),
        ("ly", ""),
        ("es", ""),
        ("s", ""),
    )

    def stem(self, token: str) -> str:
        if len(token) <= 3:
            return token

        for suffix, replacement in self.SUFFIX_RULES:
            if token.endswith(suffix) and len(token) > len(suffix) + 2:
                return token[: -len(suffix)] + replacement

        if token.endswith("ies") and len(token) > 5:
            return token[:-3] + "y"

        return token


class _StemmedTextMixin:
    def __init__(
            self,
            stemming_algorithm: str = "porter",
            naive_token_reduction_factor: float = 0.7,
            naive_quality_adjustment: float = 0.97,
            *args,
            **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.stemming_algorithm = stemming_algorithm
        self.naive_token_reduction_factor = naive_token_reduction_factor
        self.naive_quality_adjustment = naive_quality_adjustment
        self._stemmer = self._build_stemmer(stemming_algorithm)

    def _build_stemmer(self, stemming_algorithm: str):
        if stemming_algorithm != "porter":
            raise ValueError(f"Unsupported stemming algorithm: {stemming_algorithm}")

        if _PorterStemmer is not None:
            return _PorterStemmer()

        return _FallbackStemmer()

    def get_id_params(self):
        id_params = super().get_id_params()
        return {
            "stemming_algorithm": self.stemming_algorithm,
            "naive_token_reduction_factor": self.naive_token_reduction_factor,
            "naive_quality_adjustment": self.naive_quality_adjustment,
            **id_params,
        }

    def get_op_params(self):
        op_params = super().get_op_params()
        return {
            "stemming_algorithm": self.stemming_algorithm,
            "naive_token_reduction_factor": self.naive_token_reduction_factor,
            "naive_quality_adjustment": self.naive_quality_adjustment,
            **op_params,
        }

    def _is_string_field(self, field_annotation: Any) -> bool:
        field_annotation = self._unwrap_optional_annotation(field_annotation)
        return field_annotation is str

    def _is_list_string_field(self, field_annotation: Any) -> bool:
        field_annotation = self._unwrap_optional_annotation(field_annotation)
        return get_origin(field_annotation) is list and get_args(field_annotation) == (str,)

    def _unwrap_optional_annotation(self, field_annotation: Any) -> Any:
        args = tuple(arg for arg in get_args(field_annotation) if arg is not type(None))
        if len(args) == 1:
            return args[0]

        return field_annotation

    def _stem_token(self, token: str) -> str:
        stemmed_token = self._stemmer.stem(token.lower())

        if token.isupper():
            return stemmed_token.upper()
        if token[:1].isupper():
            return stemmed_token.capitalize()

        return stemmed_token

    def _stem_text(self, text: str) -> str:
        # Preserve punctuation and layout so we perturb the record less aggressively.
        return re.sub(r"[A-Za-z][A-Za-z0-9']*", lambda match: self._stem_token(match.group(0)), text)

    def _stem_field_value(self, field_annotation: Any, value: Any) -> Any:
        if value is None:
            return value

        if self._is_string_field(field_annotation) and isinstance(value, str):
            return self._stem_text(value)

        if self._is_list_string_field(field_annotation) and isinstance(value, list):
            return [self._stem_text(item) if isinstance(item, str) else item for item in value]

        return value

    def get_stemmed_candidate(self, candidate: DataRecord, input_fields: list[str]) -> DataRecord:
        candidate_copy = candidate.copy()
        for field_name in input_fields:
            field_info = candidate.get_field_type(field_name)
            if field_info is None:
                continue
            candidate_copy[field_name] = self._stem_field_value(field_info.annotation, candidate[field_name])

        return candidate_copy

    def _adjust_naive_cost_estimates(self, op_cost_estimates: OperatorCostEstimates) -> OperatorCostEstimates:
        op_cost_estimates.time_per_record *= self.naive_token_reduction_factor
        op_cost_estimates.time_per_record_lower_bound = op_cost_estimates.time_per_record
        op_cost_estimates.time_per_record_upper_bound = op_cost_estimates.time_per_record

        op_cost_estimates.cost_per_record *= self.naive_token_reduction_factor
        op_cost_estimates.cost_per_record_lower_bound = op_cost_estimates.cost_per_record
        op_cost_estimates.cost_per_record_upper_bound = op_cost_estimates.cost_per_record

        op_cost_estimates.quality *= self.naive_quality_adjustment
        op_cost_estimates.quality_lower_bound = op_cost_estimates.quality
        op_cost_estimates.quality_upper_bound = op_cost_estimates.quality

        return op_cost_estimates


class StemmedConvertBonded(_StemmedTextMixin, LLMConvertBonded):
    def naive_cost_estimates(self, source_op_cost_estimates: OperatorCostEstimates) -> OperatorCostEstimates:
        return self._adjust_naive_cost_estimates(super().naive_cost_estimates(source_op_cost_estimates))

    def convert(self, candidate: DataRecord, fields: dict[str, FieldInfo]) -> tuple[dict[str, list], GenerationStats]:
        input_fields = self.get_input_fields()
        stemmed_candidate = self.get_stemmed_candidate(candidate, input_fields)
        gen_kwargs = {"project_cols": input_fields, "output_schema": self.output_schema}

        field_answers, _, generation_stats, _ = self.generator(stemmed_candidate, fields, **gen_kwargs)

        if len(field_answers) > 1:
            for field_name, answers in field_answers.items():
                if answers is None:
                    single_field_answers, _, single_field_stats, _ = self.generator(
                        stemmed_candidate,
                        {field_name: fields[field_name]},
                        **gen_kwargs,
                    )
                    field_answers.update(single_field_answers)
                    generation_stats += single_field_stats

        return field_answers, generation_stats


class StemmedFilter(_StemmedTextMixin, LLMFilter):
    def naive_cost_estimates(self, source_op_cost_estimates: OperatorCostEstimates) -> OperatorCostEstimates:
        return self._adjust_naive_cost_estimates(super().naive_cost_estimates(source_op_cost_estimates))

    def filter(self, candidate: DataRecord) -> tuple[dict[str, bool], GenerationStats]:
        input_fields = self.get_input_fields()
        stemmed_candidate = self.get_stemmed_candidate(candidate, input_fields)
        gen_kwargs = {"project_cols": input_fields, "filter_condition": self.filter_obj.filter_condition}
        fields = {
            "passed_operator": FieldInfo(annotation=bool, description="Whether the record passed the filter operation")}
        field_answers, _, generation_stats, _ = self.generator(stemmed_candidate, fields, **gen_kwargs)
        return field_answers, generation_stats
