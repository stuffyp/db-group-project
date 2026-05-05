"""
Flatten raw JSONL stats files into a single training CSV.

Reads all *.jsonl files produced by collect.py (one JSON object per line)
and concatenates them into a CSV with one row per (record, physical_op, model).

USAGE
-----
    python flatten.py
    python flatten.py --runs-dir artifacts/learned_cost_model/raw/runs/ --output artifacts/learned_cost_model/raw/training_data.csv
"""

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
ARTIFACT_ROOT = ROOT / "artifacts" / "learned_cost_model"
DEFAULT_RUNS_DIR = ARTIFACT_ROOT / "raw" / "runs"
DEFAULT_OUTPUT   = ARTIFACT_ROOT / "raw" / "training_data.csv"

# Ordered list of output columns. Matches Section 2 of the plan.
COLUMNS = [
    # -- Physical op details --
    "physical_op_type",
    # -- Model details --
    "model",
    # -- Document details --
    "record_id",
    "document",
    "title",
    "qas_id",
    "is_impossible",
    # -- Output details (post-execution measurements) --
    "input_text_tokens",
    "output_text_tokens",
    "cost_per_record",
    "time_per_record",
    "llm_call_duration_secs",
    "quality",          # None until scored by quality.py
    "passed_operator",
    "answer",
    "cache_read_tokens",
    "cache_creation_tokens",
]


def _flatten_row(raw: dict) -> dict:
    """Map a raw JSONL record (RecordOpStats + metadata) to a flat training row."""
    return {col: raw.get(col) for col in COLUMNS}


def flatten(runs_dir: Path, output: Path) -> pd.DataFrame:
    jsonl_files = sorted(runs_dir.glob("*.jsonl"))
    if not jsonl_files:
        print(f"No *.jsonl files found in {runs_dir}")
        return pd.DataFrame()

    all_rows = []
    for path in jsonl_files:
        count = 0
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                    all_rows.append(_flatten_row(raw))
                    count += 1
                except json.JSONDecodeError as e:
                    print(f"  WARNING: skipping malformed line in {path.name}: {e}")
        print(f"  {path.name}: {count} records")

    if not all_rows:
        print("No records found.")
        return pd.DataFrame()

    df = pd.DataFrame(all_rows, columns=COLUMNS)
    df.to_csv(output, index=False)
    print(f"\nWrote {len(df)} rows → {output}")
    return df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Flatten execution stats into a training CSV.")
    p.add_argument(
        "--runs-dir",
        default=str(DEFAULT_RUNS_DIR),
        help=f"Directory containing *.jsonl files (default: {DEFAULT_RUNS_DIR})",
    )
    p.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help=f"Output CSV path (default: {DEFAULT_OUTPUT})",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    flatten(Path(args.runs_dir), Path(args.output))
