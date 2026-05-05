"""Clean, relabel, and featurize collected operator execution rows."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

from learned_cost_model.paths import CLEAN_TRAINING_DATA, PREP_REPORT, RAW_ENTRIES, RAW_TRAINING_DATA
from learned_cost_model.quality import (
    gold_texts_from_answers,
    score_convert_correctness,
    score_convert_strict,
    score_filter,
)


BOOL_TRUE = {"true", "1", "yes", "y", "t"}
BOOL_FALSE = {"false", "0", "no", "n", "f", ""}


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or pd.isna(value):
        return False
    lowered = str(value).strip().lower()
    if lowered in BOOL_TRUE:
        return True
    if lowered in BOOL_FALSE:
        return False
    return bool(value)


def parse_answer(value: Any) -> dict[str, Any] | None:
    """Parse the answer column after CSV round-tripping."""
    if isinstance(value, dict):
        return value
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    try:
        parsed = ast.literal_eval(str(value))
    except (SyntaxError, ValueError):
        return {"answer": str(value)}
    return parsed if isinstance(parsed, dict) else {"answer": parsed}


def extract_qas_category(document: str, qas_id: str) -> str:
    if document == "cuad" and "__" in qas_id:
        tail = qas_id.rsplit("__", 1)[-1]
        return re.sub(r"_\d+$", "", tail)
    return document


def split_for_title(title: str, train_pct: int = 70, dev_pct: int = 15) -> str:
    """Deterministically assign a title to train/dev/test to avoid document leakage."""
    bucket = int(hashlib.md5(title.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < train_pct:
        return "train"
    if bucket < train_pct + dev_pct:
        return "dev"
    return "test"


def load_entries(entries_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    with entries_path.open() as f:
        entries = json.load(f)
    return {(entry["document"], entry["qas_id"]): entry for entry in entries}


def _word_count(text: str) -> int:
    return len(str(text).split())


def _line_count(text: str) -> int:
    return 0 if not text else str(text).count("\n") + 1


def _missing_combo_report(clean_df: pd.DataFrame, entry_keys: set[tuple[str, str]]) -> dict[str, dict[str, int]]:
    report: dict[str, dict[str, int]] = {}
    for (op, model), group in clean_df.groupby(["physical_op_type", "model"], dropna=False):
        seen = set(zip(group["document"], group["qas_id"], strict=False))
        missing = entry_keys - seen
        report[f"{op}::{model}"] = {"rows": int(len(group)), "missing_entry_combinations": int(len(missing))}
    return report


def prepare_clean_data(
    training_data_path: Path = RAW_TRAINING_DATA,
    entries_path: Path = RAW_ENTRIES,
    output_path: Path = CLEAN_TRAINING_DATA,
    report_path: Path = PREP_REPORT,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    entries_by_key = load_entries(entries_path)
    raw_df = pd.read_csv(training_data_path)

    raw_df["_entry_key"] = list(zip(raw_df["document"], raw_df["qas_id"], strict=False))
    is_current_entry = raw_df["_entry_key"].isin(entries_by_key.keys())
    stale_df = raw_df[~is_current_entry].copy()
    df = raw_df[is_current_entry].copy()

    entry_rows: list[dict[str, Any]] = []
    for document, qas_id in df["_entry_key"]:
        entry = entries_by_key[(document, qas_id)]
        text = entry["text"]
        question = entry["question"]
        gold_texts = gold_texts_from_answers(entry.get("answers", []))
        entry_rows.append(
            {
                "source_text": text,
                "question": question,
                "gold_answers_json": json.dumps(gold_texts, ensure_ascii=True),
                "entry_is_impossible": bool(entry["is_impossible"]),
                "source_text_chars": len(text),
                "source_text_words": _word_count(text),
                "source_text_lines": _line_count(text),
                "question_chars": len(question),
                "question_words": _word_count(question),
                "title_chars": len(entry["title"]),
                "qas_id_chars": len(qas_id),
                "qas_category": extract_qas_category(document, qas_id),
            }
        )

    entry_df = pd.DataFrame(entry_rows, index=df.index)
    df = pd.concat([df.drop(columns=["_entry_key"]), entry_df], axis=1)

    df["is_impossible"] = df["is_impossible"].map(parse_bool)
    df["passed_operator_bool"] = df["passed_operator"].map(parse_bool)
    df["answer_parsed"] = df["answer"].map(parse_answer)
    df["quality_original"] = pd.to_numeric(df["quality"], errors="coerce")

    strict_scores: list[float] = []
    correctness_scores: list[float] = []
    selectivity_labels: list[float | None] = []
    for row in df.itertuples(index=False):
        is_convert = "Convert" in row.physical_op_type
        gold_answers = json.loads(row.gold_answers_json)
        if is_convert:
            strict_scores.append(score_convert_strict(row.answer_parsed, gold_answers, row.entry_is_impossible))
            correctness_scores.append(score_convert_correctness(row.answer_parsed, gold_answers, row.entry_is_impossible))
            selectivity_labels.append(1.0)
        else:
            filter_score = score_filter(row.passed_operator_bool, row.entry_is_impossible)
            strict_scores.append(filter_score)
            correctness_scores.append(filter_score)
            selectivity_labels.append(float(row.passed_operator_bool))

    df["quality_strict"] = strict_scores
    df["quality_correctness"] = correctness_scores
    df["selectivity_label"] = selectivity_labels
    df["split"] = df["title"].map(split_for_title)

    df["is_convert_op"] = df["physical_op_type"].str.contains("Convert").astype(int)
    df["is_filter_op"] = df["physical_op_type"].str.contains("Filter").astype(int)
    df["is_cascade_op"] = df["physical_op_type"].str.contains("Cascade").astype(int)
    df["is_stemmed_op"] = df["physical_op_type"].str.contains("Stemmed").astype(int)
    df["is_llm_op"] = df["physical_op_type"].str.startswith("LLM").astype(int)
    df["op_family"] = df["physical_op_type"].str.replace("Bonded", "", regex=False)
    df["input_text_tokens_log1p"] = pd.to_numeric(df["input_text_tokens"], errors="coerce").map(
        lambda value: pd.NA if pd.isna(value) else math.log1p(value)
    )

    report = {
        "input_rows": int(len(raw_df)),
        "clean_rows": int(len(df)),
        "stale_rows_dropped": int(len(stale_df)),
        "unique_entries": int(len(entries_by_key)),
        "split_rows": {str(k): int(v) for k, v in df["split"].value_counts().sort_index().items()},
        "split_titles": {
            str(k): int(v)
            for k, v in df[["title", "split"]].drop_duplicates()["split"].value_counts().sort_index().items()
        },
        "quality_mean_original": float(df["quality_original"].mean()),
        "quality_mean_strict": float(df["quality_strict"].mean()),
        "quality_mean_correctness": float(df["quality_correctness"].mean()),
        "missing_by_op_model": _missing_combo_report(df, set(entries_by_key.keys())),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    df_to_write = df.drop(columns=["answer_parsed"])
    df_to_write.to_csv(output_path, index=False)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    return df_to_write, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare clean learned-cost-model training data.")
    parser.add_argument("--training-data", type=Path, default=RAW_TRAINING_DATA)
    parser.add_argument("--entries", type=Path, default=RAW_ENTRIES)
    parser.add_argument("--output", type=Path, default=CLEAN_TRAINING_DATA)
    parser.add_argument("--report", type=Path, default=PREP_REPORT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, report = prepare_clean_data(args.training_data, args.entries, args.output, args.report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

