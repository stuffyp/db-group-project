"""Central paths for learned cost-model data and artifacts."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts" / "learned_cost_model"

RAW_DIR = ARTIFACT_ROOT / "raw"
PROCESSED_DIR = ARTIFACT_ROOT / "processed"
MODEL_DIR = ARTIFACT_ROOT / "models"
REPORT_DIR = ARTIFACT_ROOT / "reports"

RAW_ENTRIES = RAW_DIR / "entries.json"
RAW_TRAINING_DATA = RAW_DIR / "training_data.csv"
RAW_RUNS_DIR = RAW_DIR / "runs"

CLEAN_TRAINING_DATA = PROCESSED_DIR / "training_data_clean.csv"
PREP_REPORT = PROCESSED_DIR / "prep_report.json"

METRICS_JSON = REPORT_DIR / "metrics.json"
MODEL_CARDS_MD = REPORT_DIR / "model_cards.md"
LEARNED_PRIOR_STATS_JSON = REPORT_DIR / "learned_prior_stats.json"
MODEL_PERFORMANCE_CSV = REPORT_DIR / "model_performance.csv"
AUDIT_REPORT_JSON = REPORT_DIR / "audit_report.json"
AUDIT_REPORT_MD = REPORT_DIR / "audit_report.md"
OPTIMIZER_BENCHMARK_CSV = REPORT_DIR / "optimizer_benchmark.csv"


def ensure_artifact_dirs() -> None:
    """Create the local ignored artifact directories used by the pipeline."""
    for path in [RAW_DIR, PROCESSED_DIR, MODEL_DIR, REPORT_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def repo_relative(path: str | Path) -> str:
    """Render project-local paths without machine-specific absolute prefixes."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)

