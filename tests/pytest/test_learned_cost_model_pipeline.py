"""Smoke tests for the project-owned learned cost-model package."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from learned_cost_model.benchmark_optimizer import run_optimizer_benchmark
from learned_cost_model.integration import normalize_model_name
from learned_cost_model.prepare import prepare_clean_data, split_for_title
from learned_cost_model.quality import score_convert_correctness, score_convert_strict
from learned_cost_model.train import LEAKAGE_COLUMNS, build_feature_columns, train_all
from palimpzest.constants import Model
from palimpzest.policy import MinCost
from palimpzest.query.execution.execution_strategy_type import ExecutionStrategyType
from palimpzest.query.optimizer.cost_model import BaseCostModel
from palimpzest.query.optimizer.optimizer_strategy_type import OptimizationStrategyType
from palimpzest.query.processor.config import QueryProcessorConfig
from palimpzest.query.processor.query_processor_factory import QueryProcessorFactory


CSV_COLUMNS = [
    "physical_op_type",
    "model",
    "record_id",
    "document",
    "title",
    "qas_id",
    "is_impossible",
    "input_text_tokens",
    "output_text_tokens",
    "cost_per_record",
    "time_per_record",
    "llm_call_duration_secs",
    "quality",
    "passed_operator",
    "answer",
    "cache_read_tokens",
    "cache_creation_tokens",
]


class DummyCostModel(BaseCostModel):
    def get_costed_full_op_ids(self):
        return None

    def __call__(self, *args, **kwargs):
        raise AssertionError("DummyCostModel should not be executed in this injection test.")


def test_correctness_quality_rewards_verbose_correct_answers():
    gold = [{"text": "9/9/97", "answer_start": 10}]
    verbose = {"answer": "The Agreement Date appears to be 9/9/97, based on the signature block."}
    assert score_convert_strict({"answer": "9/9/97"}, gold, False) == 1.0
    assert score_convert_strict(verbose, gold, False) < 0.5
    assert score_convert_correctness(verbose, gold, False) > 0.7
    assert score_convert_correctness({"answer": "not related"}, gold, False) == 0.0
    assert score_convert_correctness({"answer": None}, [], True) == 1.0
    assert score_convert_correctness({"answer": "some answer"}, [], True) == 0.0


def test_feature_columns_exclude_leakage_columns():
    df = pd.DataFrame(
        {
            "physical_op_type": ["LLMFilter"],
            "model": ["gpt-4.1"],
            "document": ["test"],
            "input_text_tokens": [10],
            "source_text_chars": [100],
            "question_chars": [20],
            "answer": ["{'answer': 'x'}"],
            "gold_answers_json": ["[]"],
            "passed_operator": [True],
            "is_impossible": [False],
            "quality_correctness": [1.0],
        }
    )
    numeric, categorical = build_feature_columns(df)
    selected = set(numeric + categorical)
    assert selected
    assert not (selected & LEAKAGE_COLUMNS)
    assert "input_text_tokens" in selected
    assert "physical_op_type" in selected


def test_palimpzest_cost_model_injection_is_preserved():
    cost_model = DummyCostModel()
    config = QueryProcessorConfig(
        policy=MinCost(),
        available_models=[Model.GPT_4_1],
        execution_strategy=ExecutionStrategyType.PARALLEL,
        optimizer_strategy=OptimizationStrategyType.PARETO,
        sentinel_execution_strategy=None,
        cost_model=cost_model,
    )
    optimizer = QueryProcessorFactory._create_optimizer(config)
    assert optimizer.cost_model is cost_model
    assert optimizer.deepcopy_clean().cost_model is cost_model


def test_normalize_model_name_matches_training_names():
    assert normalize_model_name("openai/gpt-4.1-2025-04-14") == "gpt-4.1"
    assert normalize_model_name("gpt-4.1->gpt-5-2025-08-07") == "gpt-5"


def _titles_for_all_splits(titles_per_split: int = 5) -> list[str]:
    by_split: dict[str, list[str]] = {"train": [], "dev": [], "test": []}
    idx = 0
    while not all(len(titles) >= titles_per_split for titles in by_split.values()):
        title = f"Tiny Learned Cost Title {idx}"
        split = split_for_title(title)
        if len(by_split[split]) < titles_per_split:
            by_split[split].append(title)
        idx += 1
    return [title for titles in by_split.values() for title in titles]


def _write_tiny_fixture(tmp_path: Path) -> tuple[Path, Path]:
    entries = []
    rows = []
    op_cost_offsets = {
        "LLMConvertBonded": 0.00030,
        "StemmedConvertBonded": 0.00008,
        "LLMFilter": 0.00020,
        "StemmedFilter": 0.00005,
    }
    model_offsets = {"gpt-4.1": 0.00000, "gpt-5": 0.00012}

    for idx, title in enumerate(_titles_for_all_splits()):
        qas_id = f"tiny_{idx}"
        impossible = idx % 5 == 0
        answer_text = None if impossible else f"Alpha {idx}"
        passed = idx % 2 == 0
        entries.append(
            {
                "document": "tiny",
                "title": title,
                "text": f"{title} contains useful context about Alpha {idx}.\nMore text here.",
                "qas_id": qas_id,
                "question": f"What alpha marker is in {title}?",
                "answers": [] if impossible else [{"text": f"Alpha {idx}", "answer_start": 10}],
                "is_impossible": impossible,
            }
        )
        for op, op_offset in op_cost_offsets.items():
            is_filter = "Filter" in op
            for model, model_offset in model_offsets.items():
                rows.append(
                    {
                        "physical_op_type": op,
                        "model": model,
                        "record_id": f"r{idx}",
                        "document": "tiny",
                        "title": title,
                        "qas_id": qas_id,
                        "is_impossible": str(impossible),
                        "input_text_tokens": 100 + idx + (20 if "Stemmed" not in op else 0),
                        "output_text_tokens": 6 + (idx % 4) + (2 if model == "gpt-5" else 0),
                        "cost_per_record": 0.001 + idx * 0.00001 + op_offset + model_offset,
                        "time_per_record": 0.5 + idx * 0.01 + (0.2 if model == "gpt-5" else 0.0),
                        "llm_call_duration_secs": 0.5 + idx * 0.01 + (0.2 if model == "gpt-5" else 0.0),
                        "quality": 0.95 if model == "gpt-5" else 0.8,
                        "passed_operator": str(passed if is_filter else True),
                        "answer": str({"passed_operator": passed}) if is_filter else str({"answer": answer_text}),
                        "cache_read_tokens": 0,
                        "cache_creation_tokens": 0,
                    }
                )

    entries_path = tmp_path / "entries.json"
    training_path = tmp_path / "training_data.csv"
    entries_path.write_text(json.dumps(entries))
    with training_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return training_path, entries_path


def test_prepare_train_and_optimizer_benchmark_smoke(tmp_path):
    training_path, entries_path = _write_tiny_fixture(tmp_path)
    clean_path = tmp_path / "processed" / "training_data_clean.csv"
    prep_report_path = tmp_path / "processed" / "prep_report.json"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    clean_df, report = prepare_clean_data(training_path, entries_path, clean_path, prep_report_path)
    assert report["stale_rows_dropped"] == 0
    assert {"train", "dev", "test"} <= set(clean_df["split"])
    assert clean_df.groupby("title")["split"].nunique().max() == 1

    metrics = train_all(
        clean_data_path=clean_path,
        models_dir=models_dir,
        reports_dir=reports_dir,
        training_data_path=training_path,
        entries_path=entries_path,
        prep_report_path=prep_report_path,
        quick=True,
        model_names=["op_model_mean", "sklearn_hist"],
    )
    assert metrics["data"]["clean_rows"] == len(clean_df)
    assert (reports_dir / "metrics.json").exists()
    assert (reports_dir / "model_cards.md").exists()
    assert (reports_dir / "model_performance.csv").exists()
    assert (models_dir / "cost_per_record__sklearn_hist.joblib").exists()
    assert (models_dir / "selectivity__sklearn_hist.joblib").exists()

    benchmark_df = run_optimizer_benchmark(
        clean_path,
        models_dir,
        reports_dir / "optimizer_benchmark.csv",
        estimators=["naive", "op_model_mean"],
    )
    assert (reports_dir / "optimizer_benchmark.csv").exists()
    assert {"naive", "op_model_mean"} <= set(benchmark_df["estimator"])
    assert {"cost_delta_vs_naive", "latency_delta_vs_naive", "quality_delta_vs_naive"} <= set(benchmark_df.columns)
