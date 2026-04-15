"""
Step 2 of the data collection pipeline: execute physical operators on entries.json.

Reads the entries produced by sample.py, then for each
(entry, physical_op_type, model) combination instantiates the operator,
calls it, scores quality inline, and appends the result to a JSONL file.

CONFIGURATION
-------------
Edit the constants under "── CONFIGURATION ──" to control which operators,
models, and output location to use. No CLI.

OUTPUT
------
  data_collection_v2/runs/{physical_op_type}__{model_name}.jsonl
  One JSON object per line; each line is one RecordOpStats + metadata + quality.
  Files are append-only; already-processed (qas_id, document) pairs are
  skipped on re-run.
"""

import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from palimpzest.constants import PromptStrategy
from palimpzest.core.elements.records import DataRecord
from palimpzest.query.operators.convert import LLMConvertBonded
from palimpzest.query.operators.filter import LLMFilter

from palimpzest.constants import Model

from models import DocumentInput, make_convert_output_schema, make_filter

MODEL_REGISTRY: dict[str, Model] = {
    "gpt-4o":       Model.GPT_4o,
    "gpt-4o-mini":  Model.GPT_4o_MINI,
    "gpt-4.1":      Model.GPT_4_1,
    "gpt-4.1-mini": Model.GPT_4_1_MINI,
    "gpt-4.1-nano": Model.GPT_4_1_NANO,
}
from quality import score_convert, score_filter

# ── CONFIGURATION ──────────────────────────────────────────────────────────────

# Input file produced by sample.py
ENTRIES_FILE = Path(__file__).parent / "entries.json"

# Physical operators to run. Options: "LLMConvertBonded", "LLMFilter"
PHYSICAL_OP_TYPES = ["LLMConvertBonded", "LLMFilter"]

# Models to run. Must be keys in MODEL_REGISTRY (see config.py).
MODELS = ["gpt-4o-mini", "gpt-4.1-nano"]

# Output directory (created automatically)
OUTPUT_DIR = Path(__file__).parent / "runs"


# ── OUTPUT HELPERS ─────────────────────────────────────────────────────────────

def _output_path(physical_op_type: str, model_name: str) -> Path:
    return OUTPUT_DIR / f"{physical_op_type}__{model_name}.jsonl"


def _load_processed(path: Path) -> set[tuple[str, str]]:
    """Return (qas_id, document) pairs already written to the JSONL file."""
    processed: set[tuple[str, str]] = set()
    if not path.exists():
        return processed
    with open(path) as f:
        for line in f:
            try:
                row = json.loads(line)
                processed.add((row["qas_id"], row["document"]))
            except (json.JSONDecodeError, KeyError):
                pass
    return processed


def _save_row(row: dict, path: Path) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


# ── OPERATOR EXECUTION ─────────────────────────────────────────────────────────

def _build_metadata(entry: dict, physical_op_type: str, model_name: str) -> dict:
    return {
        "physical_op_type": physical_op_type,
        "model":            model_name,
        "document":         entry["document"],
        "title":            entry["title"],
        "qas_id":           entry["qas_id"],
        "is_impossible":    entry["is_impossible"],
    }


def run_convert(entry: dict, model_name: str) -> list[dict]:
    """Run LLMConvertBonded for one entry; return one row per output DataRecord."""
    model = MODEL_REGISTRY[model_name]
    output_schema = make_convert_output_schema(entry["question"])

    op = LLMConvertBonded(
        input_schema=DocumentInput,
        output_schema=output_schema,
        model=model,
        prompt_strategy=PromptStrategy.MAP,
        logical_op_id=f"convert_{entry['qas_id']}",
    )

    record = DataRecord(
        data_item=DocumentInput(title=entry["title"], text=entry["text"]),
        source_indices=[0],
    )
    result_set = op(record)

    metadata = _build_metadata(entry, "LLMConvertBonded", model_name)
    rows = []
    for stats in result_set.record_op_stats:
        row = {**stats.model_dump(mode="json"), **metadata}
        row["quality"] = score_convert(
            answer=row.get("answer"),
            answers=entry["answers"],
            is_impossible=entry["is_impossible"],
        )
        rows.append(row)
    return rows


def run_filter(entry: dict, model_name: str) -> list[dict]:
    """Run LLMFilter for one entry; return one row per output DataRecord."""
    model = MODEL_REGISTRY[model_name]
    filter_obj = make_filter(entry["question"])

    op = LLMFilter(
        input_schema=DocumentInput,
        output_schema=DocumentInput,
        filter=filter_obj,
        model=model,
        prompt_strategy=PromptStrategy.FILTER,
        logical_op_id=f"filter_{entry['qas_id']}",
    )

    record = DataRecord(
        data_item=DocumentInput(title=entry["title"], text=entry["text"]),
        source_indices=[0],
    )
    result_set = op(record)

    metadata = _build_metadata(entry, "LLMFilter", model_name)
    rows = []
    for stats in result_set.record_op_stats:
        row = {**stats.model_dump(mode="json"), **metadata}
        row["quality"] = score_filter(
            passed_operator=row.get("passed_operator"),
            is_impossible=entry["is_impossible"],
        )
        rows.append(row)
    return rows


_RUN_FN = {
    "LLMConvertBonded": run_convert,
    "LLMFilter":        run_filter,
}


# ── MAIN ───────────────────────────────────────────────────────────────────────

def main() -> None:
    with open(ENTRIES_FILE) as f:
        entries = json.load(f)
    print(f"Loaded {len(entries)} entries from {ENTRIES_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_calls = len(entries) * len(PHYSICAL_OP_TYPES) * len(MODELS)
    print(f"Total API calls: {total_calls}  ({len(entries)} entries × {len(PHYSICAL_OP_TYPES)} ops × {len(MODELS)} models)\n")

    for physical_op_type in PHYSICAL_OP_TYPES:
        run_fn = _RUN_FN[physical_op_type]
        for model_name in MODELS:
            out_path = _output_path(physical_op_type, model_name)
            processed = _load_processed(out_path)
            skipped = sum(
                1 for e in entries if (e["qas_id"], e["document"]) in processed
            )
            print(f"[{physical_op_type} / {model_name}]  {skipped} already done  →  {out_path.name}")

            completed = 0
            for i, entry in enumerate(entries):
                if (entry["qas_id"], entry["document"]) in processed:
                    continue
                try:
                    rows = run_fn(entry, model_name)
                    for row in rows:
                        _save_row(row, out_path)
                    processed.add((entry["qas_id"], entry["document"]))
                    completed += 1
                    if completed % 50 == 0:
                        print(f"  ... {i + 1}/{len(entries)}")
                except Exception as e:
                    print(f"  ERROR  qas_id={entry['qas_id']!r}  model={model_name}  op={physical_op_type}")
                    print(f"         {type(e).__name__}: {e}")
                    traceback.print_exc()

            print(f"  [{physical_op_type} / {model_name}] done.  {completed} new rows written.\n")


if __name__ == "__main__":
    main()
