import pytest
from pydantic import BaseModel, Field
from pydantic.fields import FieldInfo

from palimpzest.constants import Cardinality, Model
from palimpzest.core.elements.filters import Filter
from palimpzest.core.elements.records import DataRecord
from palimpzest.core.models import GenerationStats
from palimpzest.query.operators.cascade import CascadeConvertBonded, CascadeFilter
from palimpzest.query.operators.logical import ConvertScan, FilteredScan
from palimpzest.query.operators.stem import StemmedConvertBonded, StemmedFilter
from palimpzest.query.optimizer.primitives import LogicalExpression
from palimpzest.query.optimizer.rules import CascadeRule, StemRule


class TextInputSchema(BaseModel):
    text: str = Field(description="Description of a document")
    age: int = Field(description="Auxiliary numeric field")


class OutputSchema(BaseModel):
    label: str = Field(description="Predicted label")


def _make_text_record(text: str = "Running runners breached the agreement repeatedly.") -> DataRecord:
    return DataRecord(TextInputSchema(text=text, age=3), source_indices=[0])


def _make_generation_stats(total_llm_calls: float = 1.0) -> GenerationStats:
    return GenerationStats(
        cost_per_record=1.0,
        llm_call_duration_secs=0.2,
        input_text_tokens=10.0,
        output_text_tokens=3.0,
        total_llm_calls=total_llm_calls,
    )


def _make_logical_expression(operator, generated_fields: dict[str, FieldInfo]) -> LogicalExpression:
    return LogicalExpression(
        operator=operator,
        input_group_ids=[0],
        input_fields={field_name: TextInputSchema.model_fields[field_name] for field_name in
                      TextInputSchema.model_fields},
        depends_on_field_names={"text"},
        generated_fields=generated_fields,
        group_id=1,
    )


def test_stemmed_filter_stems_text_before_generation(mocker):
    filter_op = StemmedFilter(
        input_schema=TextInputSchema,
        output_schema=TextInputSchema,
        filter=Filter("mentions a breach"),
        model=Model.GPT_4o_MINI,
        logical_op_id="stem-filter",
        depends_on=["text"],
    )
    input_record = _make_text_record()
    expected_text = filter_op.get_stemmed_candidate(input_record, ["text"]).text

    def side_effect(candidate, fields, right_candidate=None, json_output=True, **kwargs):
        assert candidate.text == expected_text
        return {"passed_operator": True}, None, _make_generation_stats(), []

    filter_op.generator = mocker.Mock(side_effect=side_effect)
    record_set = filter_op(input_record)

    assert len(record_set) == 1
    assert record_set[0]._passed_operator is True


def test_stemmed_text_preserves_document_structure():
    filter_op = StemmedFilter(
        input_schema=TextInputSchema,
        output_schema=TextInputSchema,
        filter=Filter("mentions a breach"),
        model=Model.GPT_4o_MINI,
        logical_op_id="stem-filter-structure",
        depends_on=["text"],
    )

    stemmed_text = filter_op._stem_text("Section 5.2(b) describes breaches repeatedly.")

    assert "5.2(b)" in stemmed_text
    assert stemmed_text.endswith(".")


def test_stemmed_map_stems_text_before_generation(mocker):
    map_op = StemmedConvertBonded(
        input_schema=TextInputSchema,
        output_schema=OutputSchema,
        model=Model.GPT_4o_MINI,
        logical_op_id="stem-map",
        depends_on=["text"],
    )
    input_record = _make_text_record()
    expected_text = map_op.get_stemmed_candidate(input_record, ["text"]).text

    def side_effect(candidate, fields, right_candidate=None, json_output=True, **kwargs):
        assert candidate.text == expected_text
        return {"label": ["breach"]}, None, _make_generation_stats(), []

    map_op.generator = mocker.Mock(side_effect=side_effect)
    record_set = map_op(input_record)

    assert len(record_set) == 1
    assert record_set[0].label == "breach"


def test_cascade_filter_short_circuits_when_confident(mocker):
    filter_op = CascadeFilter(
        input_schema=TextInputSchema,
        output_schema=TextInputSchema,
        filter=Filter("mentions a breach"),
        small_model=Model.GPT_4_1_NANO,
        model=Model.GPT_4o,
        logical_op_id="cascade-filter-short",
        depends_on=["text"],
    )
    input_record = _make_text_record()

    filter_op.small_generator = mocker.Mock(
        return_value=({"passed_operator": True, "_confidence": 0.95}, None, _make_generation_stats(), [])
    )
    filter_op.generator = mocker.Mock(return_value=None)

    record_set = filter_op(input_record)

    assert len(record_set) == 1
    assert record_set[0]._passed_operator is True
    assert filter_op.small_generator.call_count == 1
    assert filter_op.generator.call_count == 0


def test_cascade_filter_falls_back_when_confidence_is_low(mocker):
    filter_op = CascadeFilter(
        input_schema=TextInputSchema,
        output_schema=TextInputSchema,
        filter=Filter("mentions a breach"),
        small_model=Model.GPT_4_1_NANO,
        model=Model.GPT_4o,
        logical_op_id="cascade-filter-fallback",
        depends_on=["text"],
        confidence_threshold=0.8,
    )
    input_record = _make_text_record()

    filter_op.small_generator = mocker.Mock(
        return_value=({"passed_operator": False, "_confidence": 0.2}, None, _make_generation_stats(), [])
    )
    filter_op.generator = mocker.Mock(
        return_value=({"passed_operator": True}, None, _make_generation_stats(), [])
    )

    record_set = filter_op(input_record)

    assert len(record_set) == 1
    assert record_set[0]._passed_operator is True
    assert record_set.record_op_stats[0].total_llm_calls == pytest.approx(2.0)


def test_cascade_map_falls_back_when_confidence_is_low(mocker):
    map_op = CascadeConvertBonded(
        input_schema=TextInputSchema,
        output_schema=OutputSchema,
        small_model=Model.GPT_4_1_NANO,
        model=Model.GPT_4o,
        logical_op_id="cascade-map",
        depends_on=["text"],
        cardinality=Cardinality.ONE_TO_ONE,
        confidence_threshold=0.8,
    )
    input_record = _make_text_record()

    map_op.small_generator = mocker.Mock(
        return_value=({"label": ["uncertain"], "_confidence": 0.25}, None, _make_generation_stats(), [])
    )
    map_op.generator = mocker.Mock(
        return_value=({"label": ["breach"]}, None, _make_generation_stats(), [])
    )

    record_set = map_op(input_record)

    assert len(record_set) == 1
    assert record_set[0].label == "breach"
    assert record_set.record_op_stats[0].total_llm_calls == pytest.approx(2.0)


def test_cascade_map_falls_back_when_small_model_returns_missing_value(mocker):
    map_op = CascadeConvertBonded(
        input_schema=TextInputSchema,
        output_schema=OutputSchema,
        small_model=Model.GPT_4_1_NANO,
        model=Model.GPT_4o,
        logical_op_id="cascade-map-missing",
        depends_on=["text"],
        cardinality=Cardinality.ONE_TO_ONE,
        confidence_threshold=0.8,
    )
    input_record = _make_text_record()

    map_op.small_generator = mocker.Mock(
        return_value=({"label": [None], "_confidence": 0.99}, None, _make_generation_stats(), [])
    )
    map_op.generator = mocker.Mock(
        return_value=({"label": ["breach"]}, None, _make_generation_stats(), [])
    )

    record_set = map_op(input_record)

    assert len(record_set) == 1
    assert record_set[0].label == "breach"
    assert record_set.record_op_stats[0].total_llm_calls == pytest.approx(2.0)


def test_stem_rule_substitutes_text_filter():
    logical_op = FilteredScan(
        input_schema=TextInputSchema,
        output_schema=TextInputSchema,
        filter=Filter("mentions a breach"),
        depends_on=["text"],
    )
    logical_expr = _make_logical_expression(logical_op, generated_fields={})

    physical_exprs = StemRule.substitute(
        logical_expr,
        verbose=False,
        available_models=[Model.GPT_4o_MINI],
        reasoning_effort="default",
    )

    assert len(physical_exprs) == 1
    assert all(isinstance(expr.operator, StemmedFilter) for expr in physical_exprs)


def test_cascade_rule_substitutes_text_map():
    logical_op = ConvertScan(
        input_schema=TextInputSchema,
        output_schema=OutputSchema,
        cardinality=Cardinality.ONE_TO_ONE,
        depends_on=["text"],
    )
    logical_expr = _make_logical_expression(logical_op, generated_fields={"label": OutputSchema.model_fields["label"]})

    physical_exprs = CascadeRule.substitute(
        logical_expr,
        verbose=False,
        available_models=[Model.GPT_4_1_NANO, Model.GPT_4o],
        reasoning_effort="default",
    )

    assert len(physical_exprs) >= 1
    assert all(isinstance(expr.operator, CascadeConvertBonded) for expr in physical_exprs)
