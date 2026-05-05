"""
Step 2 of the data collection pipeline: execute physical operators on entries.json.

Reads the entries produced by sample.py, then for each
(entry, physical_op_type, model) combination instantiates the operator,
calls it, scores quality inline, and appends the result to a JSONL file.

USAGE
-----
  python collect.py
  python collect.py --entries entries.json --ops LLMConvertBonded LLMFilter --models gpt-4o-mini gpt-4.1-nano --output-dir runs/

OUTPUT
------
  artifacts/learned_cost_model/raw/runs/{physical_op_type}__{model_name}.jsonl
  One JSON object per line; each line is one RecordOpStats + metadata + quality.
  Files are append-only; already-processed (qas_id, document) pairs are
  skipped on re-run.
"""

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
ARTIFACT_ROOT = ROOT / "artifacts" / "learned_cost_model"

from palimpzest.constants import PromptStrategy
from palimpzest.core.elements.records import DataRecord
from palimpzest.query.operators.convert import LLMConvertBonded
from palimpzest.query.operators.filter import LLMFilter
from palimpzest.query.operators.cascade import CascadeConvertBonded, CascadeFilter
from palimpzest.query.operators.stem import StemmedConvertBonded, StemmedFilter

from palimpzest.constants import Model

from models import DocumentInput, make_convert_output_schema, make_filter

MODEL_REGISTRY: dict[str, Model] = {
    "gpt-4o":       Model.GPT_4o,
    "gpt-4o-mini":  Model.GPT_4o_MINI,
    "gpt-4.1":      Model.GPT_4_1, #
    "gpt-4.1-mini": Model.GPT_4_1_MINI,
    "gpt-4.1-nano": Model.GPT_4_1_NANO,
    "gpt-5": Model.GPT_5, #
    "gpt-5.2": Model.GPT_5_2, #
}

CASCADE_SMALL_MODEL = Model.GPT_4_1_MINI

CASCADE_OP_TYPES = (CascadeConvertBonded, CascadeFilter)
from quality import score_convert, score_filter

# ── DEFAULTS ───────────────────────────────────────────────────────────────────

DEFAULT_ENTRIES_FILE  = ARTIFACT_ROOT / "raw" / "entries.json"
DEFAULT_PHYSICAL_OPS  = ["LLMConvertBonded", "LLMFilter"]
DEFAULT_MODELS        = ["gpt-4o-mini", "gpt-4.1-nano"]
DEFAULT_OUTPUT_DIR    = ARTIFACT_ROOT / "raw" / "runs"


# ── OUTPUT HELPERS ─────────────────────────────────────────────────────────────

def _output_path(output_dir: Path, physical_op_type: str, model_name: str) -> Path:
    return output_dir / f"{physical_op_type}__{model_name}.jsonl"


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

def make_run_convert(op_type: type) -> Callable[[dict, str], list[dict]]:
    def run_convert(entry: dict, model_name: str) -> list[dict]:
        model = MODEL_REGISTRY[model_name]
        output_schema = make_convert_output_schema(entry["question"])

        extra_kwargs = {}
        if op_type in CASCADE_OP_TYPES:
            extra_kwargs["small_model"] = CASCADE_SMALL_MODEL

        op = op_type(
            input_schema=DocumentInput,
            output_schema=output_schema,
            model=model,
            prompt_strategy=PromptStrategy.MAP,
            logical_op_id=f"convert_{entry['qas_id']}",
            **extra_kwargs,
        )

        record = DataRecord(
            data_item=DocumentInput(title=entry["title"], text=entry["text"]),
            source_indices=[0],
        )
        result_set = op(record)

        metadata = _build_metadata(entry, op_type.__name__, model_name)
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
    return run_convert

def make_run_filter(op_type: type) -> Callable[[dict, str], list[dict]]:
    def run_filter(entry: dict, model_name: str) -> list[dict]:
        model = MODEL_REGISTRY[model_name]
        filter_obj = make_filter(entry["question"])

        extra_kwargs = {}
        if op_type in CASCADE_OP_TYPES:
            extra_kwargs["small_model"] = CASCADE_SMALL_MODEL

        op = op_type(
            input_schema=DocumentInput,
            output_schema=DocumentInput,
            filter=filter_obj,
            model=model,
            prompt_strategy=PromptStrategy.FILTER,
            logical_op_id=f"filter_{entry['qas_id']}",
            **extra_kwargs,
        )

        record = DataRecord(
            data_item=DocumentInput(title=entry["title"], text=entry["text"]),
            source_indices=[0],
        )
        result_set = op(record)

        metadata = _build_metadata(entry, op_type.__name__, model_name)
        rows = []
        for stats in result_set.record_op_stats:
            row = {**stats.model_dump(mode="json"), **metadata}
            row["quality"] = score_filter(
                passed_operator=row.get("passed_operator"),
                is_impossible=entry["is_impossible"],
            )
            rows.append(row)
        return rows
    return run_filter

_RUN_FN = {
    "LLMConvertBonded":     run_convert,
    "LLMFilter":            run_filter,
    "StemmedConvertBonded": make_run_convert(StemmedConvertBonded),
    "CascadeConvertBonded": make_run_convert(CascadeConvertBonded),
    "StemmedFilter":        make_run_filter(StemmedFilter),
    "CascadeFilter":        make_run_filter(CascadeFilter),
}

# ── MAIN ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Execute physical operators on sampled entries.")
    p.add_argument(
        "--entries",
        type=Path,
        default=DEFAULT_ENTRIES_FILE,
        help=f"entries.json produced by sample.py (default: {DEFAULT_ENTRIES_FILE})",
    )
    p.add_argument(
        "--ops",
        nargs="+",
        choices=list(_RUN_FN),
        default=DEFAULT_PHYSICAL_OPS,
        metavar="OP",
        help=f"physical operators to run (default: {DEFAULT_PHYSICAL_OPS})",
    )
    p.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_REGISTRY),
        default=DEFAULT_MODELS,
        metavar="MODEL",
        help=f"models to run (default: {DEFAULT_MODELS})",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"directory for output JSONL files (default: {DEFAULT_OUTPUT_DIR})",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    entries_file  = args.entries
    physical_ops  = args.ops
    models        = args.models
    output_dir    = args.output_dir

    with open(entries_file) as f:
        entries = json.load(f)
    print(f"Loaded {len(entries)} entries from {entries_file}")

    output_dir.mkdir(parents=True, exist_ok=True)

    total_calls = len(entries) * len(physical_ops) * len(models)
    print(f"Total API calls: {total_calls}  ({len(entries)} entries × {len(physical_ops)} ops × {len(models)} models)\n")

    for physical_op_type in physical_ops:
        run_fn = _RUN_FN[physical_op_type]
        for model_name in models:
            out_path = _output_path(output_dir, physical_op_type, model_name)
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
