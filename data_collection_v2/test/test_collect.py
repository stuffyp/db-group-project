"""
Integration tests for collect.py using the small test dataset in test/test_data/.

Makes real LLM API calls (gpt-4o-mini), so OPENAI_API_KEY must be set.
No stratified sampling -- all 3 entries in the test dataset are used.

Test cases cover:
  - test_single_001: one ground-truth answer span
  - test_null_001:   is_impossible=True (no answer in document)
  - test_multi_001:  multiple ground-truth answer spans

Run with:
    cd data_collection_v2/test
    pytest test_collect.py -v
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from collect import run_convert, run_filter, _save_row

# ── Test dataset ───────────────────────────────────────────────────────────────

TEST_DATA_PATH = Path(__file__).parent / "test_data" / "test.json"
TEST_RUNS_DIR  = Path(__file__).parent / "test_runs"
MODEL = "gpt-4o-mini"

SINGLE_ANSWER_ID = "test_single_001"
NULL_ANSWER_ID   = "test_null_001"
MULTI_ANSWER_ID  = "test_multi_001"

REQUIRED_METADATA = frozenset({
    "physical_op_type", "model", "document", "title", "qas_id", "is_impossible",
})
REQUIRED_STATS = frozenset({
    "input_text_tokens", "output_text_tokens", "cost_per_record",
    "time_per_record", "llm_call_duration_secs",
})


# ── Fixtures ───────────────────────────────────────────────────────────────────

def _load_test_entries() -> list[dict]:
    """Load all entries from the test dataset without any sampling."""
    with open(TEST_DATA_PATH) as f:
        raw = json.load(f)
    entries = []
    for article in raw["data"]:
        for para in article["paragraphs"]:
            for qa in para["qas"]:
                entries.append({
                    "document":      "test",
                    "title":         article["title"],
                    "text":          para["context"],
                    "qas_id":        qa["id"],
                    "question":      qa["question"],
                    "answers":       qa.get("answers", []),
                    "is_impossible": qa["is_impossible"],
                })
    return entries


@pytest.fixture(scope="session")
def test_entries() -> list[dict]:
    return _load_test_entries()


@pytest.fixture(scope="session", autouse=True)
def clear_test_runs() -> None:
    """Clear test_runs/ before each session so results are always fresh."""
    if TEST_RUNS_DIR.exists():
        for f in TEST_RUNS_DIR.glob("*.jsonl"):
            f.unlink()
    TEST_RUNS_DIR.mkdir(parents=True, exist_ok=True)


@pytest.fixture(scope="session")
def convert_rows(test_entries) -> dict[str, list[dict]]:
    """Run LLMConvertBonded once per session; save rows to test_runs/."""
    results = {}
    for e in test_entries:
        rows = run_convert(e, MODEL)
        out_path = TEST_RUNS_DIR / f"LLMConvertBonded__{MODEL}.jsonl"
        for row in rows:
            _save_row(row, out_path)
        results[e["qas_id"]] = rows
    return results


@pytest.fixture(scope="session")
def filter_rows(test_entries) -> dict[str, list[dict]]:
    """Run LLMFilter once per session; save rows to test_runs/."""
    results = {}
    for e in test_entries:
        rows = run_filter(e, MODEL)
        out_path = TEST_RUNS_DIR / f"LLMFilter__{MODEL}.jsonl"
        for row in rows:
            _save_row(row, out_path)
        results[e["qas_id"]] = rows
    return results


# ── Output schema tests ────────────────────────────────────────────────────────

class TestOutputSchema:
    """Verify that every row returned by run_convert/run_filter has the right shape."""

    def test_convert_has_all_metadata_fields(self, convert_rows):
        row = convert_rows[SINGLE_ANSWER_ID][0]
        missing = REQUIRED_METADATA - row.keys()
        assert not missing, f"Missing metadata fields: {missing}"

    def test_convert_has_all_stats_fields(self, convert_rows):
        row = convert_rows[SINGLE_ANSWER_ID][0]
        missing = REQUIRED_STATS - row.keys()
        assert not missing, f"Missing stats fields: {missing}"

    def test_convert_metadata_values(self, convert_rows):
        row = convert_rows[SINGLE_ANSWER_ID][0]
        assert row["physical_op_type"] == "LLMConvertBonded"
        assert row["model"] == MODEL
        assert row["document"] == "test"
        assert isinstance(row["title"], str) and row["title"]
        assert row["qas_id"] == SINGLE_ANSWER_ID
        assert isinstance(row["is_impossible"], bool)

    def test_convert_answer_is_dict_with_answer_key(self, convert_rows):
        row = convert_rows[SINGLE_ANSWER_ID][0]
        answer = row.get("answer")
        assert isinstance(answer, dict), (
            f"answer field should be a dict, got {type(answer)}: {answer!r}"
        )
        assert "answer" in answer, (
            f"answer dict missing 'answer' key; got keys: {list(answer.keys())}"
        )
        assert isinstance(answer["answer"], (str, type(None))), (
            f"answer['answer'] should be str or None, got {type(answer['answer'])}"
        )

    def test_convert_token_counts_positive(self, convert_rows):
        row = convert_rows[SINGLE_ANSWER_ID][0]
        assert row["input_text_tokens"] > 0, "input_text_tokens should be > 0"
        assert row["output_text_tokens"] > 0, "output_text_tokens should be > 0"
        assert row["cost_per_record"] >= 0

    def test_filter_has_all_required_fields(self, filter_rows):
        row = filter_rows[SINGLE_ANSWER_ID][0]
        missing = (REQUIRED_METADATA | REQUIRED_STATS) - row.keys()
        assert not missing, f"Missing fields: {missing}"

    def test_filter_metadata_values(self, filter_rows):
        row = filter_rows[SINGLE_ANSWER_ID][0]
        assert row["physical_op_type"] == "LLMFilter"
        assert row["model"] == MODEL
        assert row["document"] == "test"
        assert row["qas_id"] == SINGLE_ANSWER_ID
        assert isinstance(row["is_impossible"], bool)

    def test_filter_passed_operator_is_bool(self, filter_rows):
        row = filter_rows[SINGLE_ANSWER_ID][0]
        assert isinstance(row["passed_operator"], bool), (
            f"passed_operator should be bool, got {type(row['passed_operator'])}"
        )

    def test_json_roundtrip(self, convert_rows):
        """Row must survive json.dumps/json.loads with all field values intact."""
        row = convert_rows[SINGLE_ANSWER_ID][0]
        restored = json.loads(json.dumps(row))
        assert restored["qas_id"] == row["qas_id"]
        assert restored["physical_op_type"] == row["physical_op_type"]
        assert restored["answer"]["answer"] == row["answer"]["answer"]
        assert restored["input_text_tokens"] == row["input_text_tokens"]


# ── Single answer tests ────────────────────────────────────────────────────────

class TestSingleAnswer:
    """
    Entry: test_single_001
    Context: short paragraph about Python
    Question: "Who created the Python programming language?"
    Gold answer: "Guido van Rossum"  (one span, is_impossible=False)
    """

    def test_convert_produces_exactly_one_row(self, convert_rows):
        rows = convert_rows[SINGLE_ANSWER_ID]
        assert len(rows) == 1, (
            f"Expected 1 row for answer:str schema, got {len(rows)}"
        )

    def test_convert_answer_is_nonempty_string(self, convert_rows):
        row = convert_rows[SINGLE_ANSWER_ID][0]
        answer_text = row["answer"]["answer"]
        assert isinstance(answer_text, str), (
            f"Expected str, got {type(answer_text)}: {answer_text!r}"
        )
        assert answer_text.strip(), (
            "LLM returned an empty answer for an answerable question"
        )

    def test_convert_is_impossible_false(self, convert_rows):
        assert convert_rows[SINGLE_ANSWER_ID][0]["is_impossible"] is False

    def test_filter_produces_exactly_one_row(self, filter_rows):
        assert len(filter_rows[SINGLE_ANSWER_ID]) == 1

    def test_filter_is_impossible_false(self, filter_rows):
        assert filter_rows[SINGLE_ANSWER_ID][0]["is_impossible"] is False


# ── NULL answer tests ──────────────────────────────────────────────────────────

class TestNullAnswer:
    """
    Entry: test_null_001
    Context: same paragraph about Python
    Question: "What university did Guido van Rossum attend?"
    Gold answer: none (is_impossible=True -- not mentioned in context)

    Key invariant: the LLM is still called even when is_impossible=True.
    The operator does not short-circuit on metadata; it processes the DataRecord
    and the LLM may return an empty string or a hallucination.
    """

    def test_convert_still_produces_one_row(self, convert_rows):
        rows = convert_rows[NULL_ANSWER_ID]
        assert len(rows) == 1, (
            f"LLM should be called even for is_impossible=True; got {len(rows)} rows"
        )

    def test_convert_is_impossible_true(self, convert_rows):
        assert convert_rows[NULL_ANSWER_ID][0]["is_impossible"] is True

    def test_convert_llm_was_actually_called(self, convert_rows):
        """Positive input token count confirms the LLM call was made."""
        row = convert_rows[NULL_ANSWER_ID][0]
        assert row["input_text_tokens"] > 0, (
            "input_text_tokens is 0 -- the LLM may not have been called"
        )

    def test_convert_answer_field_present(self, convert_rows):
        """The answer dict and its 'answer' key must exist regardless of content."""
        row = convert_rows[NULL_ANSWER_ID][0]
        assert isinstance(row.get("answer"), dict), "answer field must be a dict"
        assert "answer" in row["answer"], "'answer' key must exist in answer dict"

    def test_convert_answer_value_is_str_or_none(self, convert_rows):
        """
        For is_impossible=True the LLM may return an empty string, a statement
        like 'I don't know', or None. All are acceptable; we only check the type.
        """
        value = convert_rows[NULL_ANSWER_ID][0]["answer"]["answer"]
        assert isinstance(value, (str, type(None))), (
            f"answer['answer'] should be str or None, got {type(value)}"
        )

    def test_filter_still_produces_one_row(self, filter_rows):
        assert len(filter_rows[NULL_ANSWER_ID]) == 1

    def test_filter_is_impossible_true(self, filter_rows):
        assert filter_rows[NULL_ANSWER_ID][0]["is_impossible"] is True


# ── Multiple answers tests ─────────────────────────────────────────────────────

class TestMultipleAnswers:
    """
    Entry: test_multi_001
    Context: same paragraph about Python
    Question: "What programming paradigms does Python support?"
    Gold answers: three spans (full phrase, "object-oriented", "procedural")
    is_impossible: False

    Key invariant: multiple ground-truth spans do NOT cause multiple rows.
    The output schema uses answer:str, so LLMConvertBonded always returns
    one DataRecord containing one answer string, regardless of how many
    gold spans exist.
    """

    def test_convert_produces_exactly_one_row(self, convert_rows):
        rows = convert_rows[MULTI_ANSWER_ID]
        assert len(rows) == 1, (
            f"Multiple gold spans must not produce multiple rows (answer:str "
            f"schema always yields one DataRecord); got {len(rows)}"
        )

    def test_convert_row_structure_matches_single_answer(self, convert_rows):
        """Row shape should be identical regardless of how many gold spans exist."""
        single_keys = set(convert_rows[SINGLE_ANSWER_ID][0].keys())
        multi_keys  = set(convert_rows[MULTI_ANSWER_ID][0].keys())
        assert single_keys == multi_keys, (
            f"Key mismatch between single-answer and multi-answer rows.\n"
            f"  Only in single: {single_keys - multi_keys}\n"
            f"  Only in multi:  {multi_keys - single_keys}"
        )

    def test_convert_answer_is_string(self, convert_rows):
        row = convert_rows[MULTI_ANSWER_ID][0]
        assert isinstance(row["answer"], dict)
        assert isinstance(row["answer"]["answer"], (str, type(None)))

    def test_convert_is_impossible_false(self, convert_rows):
        assert convert_rows[MULTI_ANSWER_ID][0]["is_impossible"] is False

    def test_filter_produces_exactly_one_row(self, filter_rows):
        assert len(filter_rows[MULTI_ANSWER_ID]) == 1


