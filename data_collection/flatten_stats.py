"""
Flatten raw execution stats JSON files into a single training CSV.

Reads all *__stats.json files produced by collect_cuad_data.py and extracts
one row per (document, operator, model) from the nested RecordOpStats tree.

USAGE
-----
# Flatten all runs in the default directory
    python flatten_stats.py

# Flatten a specific directory and write to a custom output path
    python flatten_stats.py --runs-dir runs/ --output training_data.csv

OUTPUT COLUMNS
--------------
Metadata:
    exp_name, operator, model_name, split, category, seed

Input features (available at prediction time):
    record_id, contract_id, input_text_tokens, output_text_tokens,
    cache_read_tokens, cache_creation_tokens, num_output_fields

Target labels:
    cost_per_record, time_per_record, quality, passed_operator

Raw timing:
    llm_call_duration_secs, fn_call_duration_secs, total_llm_calls
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

# ── Path setup ────────────────────────────────────────────────────────────────
DEFAULT_RUNS_DIR = Path(__file__).parent / "runs"
DEFAULT_OUTPUT   = Path(__file__).parent / "training_data.csv"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_exp_name(exp_name: str) -> dict:
    """
    Extract operator, model, category, and seed from an experiment name.

    Expected format: {operator}__{model}__{category_tag}__seed{N}
    """
    parts = exp_name.split("__")
    result = {"operator": None, "model_name": None, "category": None, "seed": None}
    if len(parts) >= 4:
        result["operator"]   = parts[0]
        result["model_name"] = parts[1]
        result["category"]   = parts[2].replace("-", " ")
        seed_match = re.search(r"seed(\d+)", parts[3])
        if seed_match:
            result["seed"] = int(seed_match.group(1))
    return result


def _extract_records(stats_dict: dict, exp_name: str) -> list[dict]:
    """
    Walk the nested stats tree and yield one flat row per RecordOpStats.

    The tree structure is:
        stats_dict
          sentinel_plan_stats  {plan_id -> {logical_op_id -> {full_op_id -> OperatorStats}}}
          plan_stats           {plan_id -> {full_op_id -> OperatorStats}}

    We pull from sentinel_plan_stats (covers all sampled docs) and fall back
    to plan_stats (covers the final execution) when sentinel is empty.
    """
    meta = _parse_exp_name(exp_name)
    rows = []

    def _walk_operator_stats(op_stats: dict) -> list[dict]:
        return op_stats.get("record_op_stats_lst", [])

    # Prefer sentinel_plan_stats — it covers all documents when
    # sentinel_execution_strategy="all" is used during data collection.
    sentinel = stats_dict.get("sentinel_plan_stats", {})
    for _plan_id, logical_ops in sentinel.items():
        for _logical_op_id, full_ops in logical_ops.items():
            for _full_op_id, op_stats in full_ops.items():
                for rec in _walk_operator_stats(op_stats):
                    rows.append(_flatten_record(rec, meta, exp_name))

    # If sentinel is empty (e.g., no-optimizer run), fall back to plan_stats.
    if not rows:
        plan = stats_dict.get("plan_stats", {})
        for _plan_id, full_ops in plan.items():
            for _full_op_id, op_stats in full_ops.items():
                for rec in _walk_operator_stats(op_stats):
                    rows.append(_flatten_record(rec, meta, exp_name))

    return rows


def _flatten_record(rec: dict, meta: dict, exp_name: str) -> dict:
    """Map a single RecordOpStats dict to a flat training row."""
    # num_output_fields: for ConvertOp, the number of fields generated
    generated_fields = rec.get("generated_fields") or []
    num_output_fields = len(generated_fields)

    # contract_id: stored in record_state for CUAD records
    record_state = rec.get("record_state", {})
    contract_id = record_state.get("contract_id", rec.get("record_id", ""))

    return {
        # ── Metadata ──────────────────────────────────────────────────────
        "exp_name":     exp_name,
        "operator":     meta["operator"],
        "model_name":   rec.get("model_name") or meta["model_name"],
        "category":     meta["category"],
        "seed":         meta["seed"],
        # ── Record identity ───────────────────────────────────────────────
        "record_id":    rec.get("record_id", ""),
        "contract_id":  contract_id,
        "op_name":      rec.get("op_name", ""),
        # ── Input features (available at prediction time) ─────────────────
        "input_text_tokens":      rec.get("input_text_tokens", 0.0),
        "output_text_tokens":     rec.get("output_text_tokens", 0.0),
        "cache_read_tokens":      rec.get("cache_read_tokens", 0.0),
        "cache_creation_tokens":  rec.get("cache_creation_tokens", 0.0),
        "num_output_fields":      num_output_fields,
        "filter_str":             rec.get("filter_str"),
        # ── Target labels ─────────────────────────────────────────────────
        "cost_per_record":        rec.get("cost_per_record", 0.0),
        "time_per_record":        rec.get("time_per_record", 0.0),
        "quality":                rec.get("quality"),          # None until scored
        "passed_operator":        rec.get("passed_operator", True),
        # ── Raw LLM timing ────────────────────────────────────────────────
        "llm_call_duration_secs": rec.get("llm_call_duration_secs", 0.0),
        "fn_call_duration_secs":  rec.get("fn_call_duration_secs", 0.0),
        "total_llm_calls":        rec.get("total_llm_calls", 0.0),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def flatten(runs_dir: Path, output: Path) -> pd.DataFrame:
    stats_files = sorted(runs_dir.glob("*__stats.json"))
    if not stats_files:
        print(f"No *__stats.json files found in {runs_dir}")
        return pd.DataFrame()

    all_rows = []
    for path in stats_files:
        exp_name = path.name.replace("__stats.json", "")
        with open(path) as f:
            stats_dict = json.load(f)
        rows = _extract_records(stats_dict, exp_name)
        print(f"  {path.name}: {len(rows)} records")
        all_rows.extend(rows)

    if not all_rows:
        print("No records found across all stats files.")
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df.to_csv(output, index=False)
    print(f"\nWrote {len(df)} rows → {output}")
    return df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Flatten execution stats into a training CSV.")
    p.add_argument(
        "--runs-dir",
        default=str(DEFAULT_RUNS_DIR),
        help=f"Directory containing *__stats.json files (default: {DEFAULT_RUNS_DIR})",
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
