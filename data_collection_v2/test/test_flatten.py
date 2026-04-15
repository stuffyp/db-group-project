"""
Tests for flatten.py using the pre-existing test_runs/ JSONL files.
No API calls -- reads directly from test_runs/.

Run with:
    cd data_collection_v2/test
    pytest test_flatten.py -v
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from flatten import COLUMNS, flatten

TEST_RUNS_DIR = Path(__file__).parent / "test_runs"

# Expected qas_ids in the test dataset
SINGLE_ANSWER_ID = "test_single_001"
NULL_ANSWER_ID   = "test_null_001"
MULTI_ANSWER_ID  = "test_multi_001"
ALL_QAS_IDS      = {SINGLE_ANSWER_ID, NULL_ANSWER_ID, MULTI_ANSWER_ID}

# These keys exist in the raw JSONL but must NOT leak into the flattened CSV
JSONL_ONLY_KEYS = {
    "full_op_id", "record_state", "record_parent_ids", "record_source_indices",
    "model_name", "op_details", "op_name", "logical_op_id", "plan_id",
    "source_unique_full_op_ids", "source_unique_logical_op_ids",
    "input_audio_tokens", "input_image_tokens", "embedding_input_tokens",
    "fn_call_duration_secs", "total_llm_calls", "total_embedding_llm_calls",
    "failed_convert", "join_condition", "generated_fields", "input_fields",
    "filter_str",
}


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    """Run flatten() once against test_runs/; return the resulting DataFrame."""
    out = Path(__file__).parent / "test_training_data.csv"
    result = flatten(TEST_RUNS_DIR, out)
    assert not result.empty, "flatten() returned an empty DataFrame -- check test_runs/"
    return result


@pytest.fixture(scope="module")
def convert_df(df) -> pd.DataFrame:
    return df[df["physical_op_type"] == "LLMConvertBonded"].copy()


@pytest.fixture(scope="module")
def filter_df(df) -> pd.DataFrame:
    return df[df["physical_op_type"] == "LLMFilter"].copy()


# ── Schema / column tests ──────────────────────────────────────────────────────

class TestSchema:
    def test_exact_column_set(self, df):
        """Output must have exactly the columns defined in COLUMNS -- no more, no less."""
        assert list(df.columns) == COLUMNS, (
            f"Column mismatch.\n"
            f"  Expected: {COLUMNS}\n"
            f"  Got:      {list(df.columns)}"
        )

    def test_column_count(self, df):
        assert len(df.columns) == len(COLUMNS), (
            f"Expected {len(COLUMNS)} columns, got {len(df.columns)}"
        )

    def test_column_order(self, df):
        """Column order must match COLUMNS exactly (matters for downstream pipelines)."""
        assert list(df.columns) == COLUMNS

    def test_no_leaked_jsonl_keys(self, df):
        """Raw JSONL has many extra keys that must not appear in the flattened CSV."""
        leaked = JSONL_ONLY_KEYS & set(df.columns)
        assert not leaked, f"Internal JSONL keys leaked into CSV: {leaked}"

    def test_total_row_count(self, df):
        """3 convert rows + 3 filter rows = 6 total."""
        assert len(df) == 6, f"Expected 6 rows, got {len(df)}"

    def test_quality_is_populated(self, df):
        """quality is scored inline by collect.py -- must be non-null and in [0, 1]."""
        assert df["quality"].notna().all(), (
            f"quality should be non-null for all rows; "
            f"nulls at:\n{df[df['quality'].isna()][['qas_id', 'physical_op_type']]}"
        )
        assert (df["quality"].between(0.0, 1.0)).all(), (
            f"quality must be in [0, 1]:\n{df[~df['quality'].between(0.0, 1.0)][['qas_id', 'physical_op_type', 'quality']]}"
        )


# ── Row count / completeness tests ────────────────────────────────────────────

class TestRowCompleteness:
    def test_convert_row_count(self, convert_df):
        assert len(convert_df) == 3, f"Expected 3 convert rows, got {len(convert_df)}"

    def test_filter_row_count(self, filter_df):
        assert len(filter_df) == 3, f"Expected 3 filter rows, got {len(filter_df)}"

    def test_all_qas_ids_present_in_convert(self, convert_df):
        assert set(convert_df["qas_id"]) == ALL_QAS_IDS, (
            f"Missing qas_ids in convert rows: {ALL_QAS_IDS - set(convert_df['qas_id'])}"
        )

    def test_all_qas_ids_present_in_filter(self, filter_df):
        assert set(filter_df["qas_id"]) == ALL_QAS_IDS, (
            f"Missing qas_ids in filter rows: {ALL_QAS_IDS - set(filter_df['qas_id'])}"
        )


# ── Convert-specific tests ─────────────────────────────────────────────────────

class TestConvertRows:
    def test_physical_op_type_value(self, convert_df):
        assert (convert_df["physical_op_type"] == "LLMConvertBonded").all()

    def test_answer_is_dict(self, convert_df):
        """answer column should be a dict (not a string) in the returned DataFrame."""
        for _, row in convert_df.iterrows():
            assert isinstance(row["answer"], dict), (
                f"qas_id={row['qas_id']}: answer should be dict, got {type(row['answer'])}: {row['answer']!r}"
            )

    def test_answer_has_answer_key(self, convert_df):
        for _, row in convert_df.iterrows():
            assert "answer" in row["answer"], (
                f"qas_id={row['qas_id']}: 'answer' key missing from answer dict"
            )

    def test_token_counts_are_numeric_and_positive(self, convert_df):
        for col in ["input_text_tokens", "output_text_tokens"]:
            assert pd.to_numeric(convert_df[col], errors="coerce").notna().all(), (
                f"{col} contains non-numeric values"
            )
            assert (convert_df[col] > 0).all(), f"{col} should be > 0 for all convert rows"

    def test_cost_is_numeric_and_non_negative(self, convert_df):
        costs = pd.to_numeric(convert_df["cost_per_record"], errors="coerce")
        assert costs.notna().all(), "cost_per_record contains non-numeric values"
        assert (costs >= 0).all(), "cost_per_record should be >= 0"

    def test_model_column_populated(self, convert_df):
        assert convert_df["model"].notna().all()
        assert (convert_df["model"] == "gpt-4o-mini").all()

    def test_is_impossible_preserved(self, convert_df):
        null_row = convert_df[convert_df["qas_id"] == NULL_ANSWER_ID]
        assert len(null_row) == 1
        assert bool(null_row.iloc[0]["is_impossible"]) is True, (
            "is_impossible should be True for null-answer entry"
        )

    def test_is_impossible_false_for_answerable(self, convert_df):
        for qas_id in [SINGLE_ANSWER_ID, MULTI_ANSWER_ID]:
            row = convert_df[convert_df["qas_id"] == qas_id].iloc[0]
            assert bool(row["is_impossible"]) is False, (
                f"qas_id={qas_id}: is_impossible should be False"
            )

    def test_null_answer_answer_value(self, convert_df):
        """For is_impossible=True, the LLM returned None -- must be preserved."""
        row = convert_df[convert_df["qas_id"] == NULL_ANSWER_ID].iloc[0]
        assert row["answer"]["answer"] is None, (
            f"Expected answer['answer']=None for null entry, got {row['answer']['answer']!r}"
        )

    def test_single_answer_value_nonempty(self, convert_df):
        row = convert_df[convert_df["qas_id"] == SINGLE_ANSWER_ID].iloc[0]
        answer_text = row["answer"]["answer"]
        assert isinstance(answer_text, str) and answer_text.strip(), (
            f"Expected non-empty string answer for single-answer entry, got {answer_text!r}"
        )


# ── Filter-specific tests ──────────────────────────────────────────────────────

class TestFilterRows:
    def test_physical_op_type_value(self, filter_df):
        assert (filter_df["physical_op_type"] == "LLMFilter").all()

    def test_passed_operator_is_bool(self, filter_df):
        for _, row in filter_df.iterrows():
            assert isinstance(row["passed_operator"], bool), (
                f"qas_id={row['qas_id']}: passed_operator should be bool, "
                f"got {type(row['passed_operator'])}: {row['passed_operator']!r}"
            )

    def test_null_answer_filter_passed_false(self, filter_df):
        """LLM should have correctly determined the null-answer question is unanswerable."""
        row = filter_df[filter_df["qas_id"] == NULL_ANSWER_ID].iloc[0]
        assert bool(row["passed_operator"]) is False, (
            f"Filter should return False for is_impossible=True entry, "
            f"got {row['passed_operator']!r}"
        )

    def test_is_impossible_preserved(self, filter_df):
        null_row = filter_df[filter_df["qas_id"] == NULL_ANSWER_ID].iloc[0]
        assert bool(null_row["is_impossible"]) is True

    def test_token_counts_positive(self, filter_df):
        assert (filter_df["input_text_tokens"] > 0).all()
        assert (filter_df["output_text_tokens"] > 0).all()


# ── Edge case tests ────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_empty_runs_dir_returns_empty_dataframe(self, tmp_path):
        empty_dir = tmp_path / "empty_runs"
        empty_dir.mkdir()
        result = flatten(empty_dir, tmp_path / "out.csv")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_malformed_json_line_is_skipped(self, tmp_path):
        """A corrupt line must be skipped; valid lines must still be processed."""
        runs_dir = tmp_path / "runs"
        runs_dir.mkdir()

        good_row = {col: None for col in COLUMNS}
        good_row.update({
            "physical_op_type": "LLMConvertBonded",
            "qas_id": "good_001",
            "model": "gpt-4o-mini",
            "document": "test",
            "input_text_tokens": 100.0,
            "output_text_tokens": 20.0,
            "cost_per_record": 0.001,
        })

        jsonl = runs_dir / "test__gpt-4o-mini.jsonl"
        with open(jsonl, "w") as f:
            f.write(json.dumps(good_row) + "\n")
            f.write("{this is not valid json\n")       # malformed line
            f.write(json.dumps(good_row) + "\n")       # second valid line

        result = flatten(runs_dir, tmp_path / "out.csv")
        assert len(result) == 2, (
            f"Malformed line should be skipped; expected 2 rows, got {len(result)}"
        )

    def test_missing_column_in_jsonl_produces_null(self, tmp_path):
        """If a JSONL row is missing a COLUMNS field, flatten must fill it with None."""
        runs_dir = tmp_path / "runs"
        runs_dir.mkdir()

        # Row intentionally missing cache_read_tokens and cache_creation_tokens
        sparse_row = {
            "physical_op_type": "LLMConvertBonded",
            "model": "gpt-4o-mini",
            "qas_id": "sparse_001",
            "document": "test",
            "input_text_tokens": 50.0,
            "output_text_tokens": 10.0,
            "cost_per_record": 0.0005,
        }
        jsonl = runs_dir / "sparse__gpt-4o-mini.jsonl"
        jsonl.write_text(json.dumps(sparse_row) + "\n")

        result = flatten(runs_dir, tmp_path / "out.csv")
        assert len(result) == 1
        assert pd.isna(result.iloc[0]["cache_read_tokens"]), "Missing cache_read_tokens should be null"
        assert pd.isna(result.iloc[0]["cache_creation_tokens"]), "Missing cache_creation_tokens should be null"

    def test_extra_jsonl_keys_do_not_appear_in_output(self, tmp_path):
        """Extra keys present in JSONL must not leak into the flattened output."""
        runs_dir = tmp_path / "runs"
        runs_dir.mkdir()

        row_with_extras = {col: None for col in COLUMNS}
        row_with_extras["qas_id"] = "extra_001"
        # Add keys that exist in real JSONL but must not appear in output
        row_with_extras["full_op_id"] = "some-op-hash"
        row_with_extras["record_state"] = {"title": "x", "text": "y"}
        row_with_extras["model_name"] = "gpt-4o-mini"
        row_with_extras["op_details"] = {"k": "v"}

        jsonl = runs_dir / "extras__gpt-4o-mini.jsonl"
        jsonl.write_text(json.dumps(row_with_extras) + "\n")

        result = flatten(runs_dir, tmp_path / "out.csv")
        extra_cols = set(result.columns) - set(COLUMNS)
        assert not extra_cols, f"Extra columns appeared in output: {extra_cols}"
