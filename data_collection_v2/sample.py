"""
Step 1 of the data collection pipeline: load + stratified-sample entries,
write entries.json.

No API calls. Produces a stable, inspectable snapshot of the work to be done
before collect.py makes any LLM calls.

CONFIGURATION
-------------
Edit the constants under "── CONFIGURATION ──" to control which datasets,
categories, and sampling parameters to use. No CLI.

OUTPUT
------
  artifacts/learned_cost_model/raw/entries.json
  A JSON array of entry dicts, one per (document, title, qas_id).
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

DATA_DIR = ROOT / "data"
ARTIFACT_ROOT = ROOT / "artifacts" / "learned_cost_model"

LENGTH_BUCKETS = [
    (0,      5_000),
    # (5_000,  15_000),
    # (15_000, 30_000),
    # (30_000, 80_000),
    # (80_000, float("inf")),
]

# ── CONFIGURATION ──────────────────────────────────────────────────────────────

# Datasets to sample from. Options: "cuad", "squad"
DATASETS = ["cuad", "squad"]

# ── CUAD settings ──
CUAD_SPLIT = "train"          # "test" or "train"
CUAD_CATEGORIES = [          # Set to None to include all 41 categories
    "Document Name",
    "Parties",
    "Agreement Date",
    "Non-Compete",
    "Exclusivity",
    "License Grant",
    "Most Favored Nation",
    "Liquidated Damages",
    "Uncapped Liability",
    "Third Party Beneficiary",
]
NUM_CONTRACTS_PER_BUCKET = 15   # contracts sampled per length bucket (5 buckets → 50 total)
SEED = 42

# ── SQuAD settings ──
SQUAD_SPLIT = "train"            # "test" or "train"
NUM_SQUAD_PARAGRAPHS = 20      # number of paragraphs to sample

# Output file (created automatically)
OUTPUT_FILE = ARTIFACT_ROOT / "raw" / "entries.json"


# ── DATA LOADING ───────────────────────────────────────────────────────────────

def _extract_cuad_category(qas_id: str) -> str:
    """Extract category name from a CUAD qas_id.

    Test split format: '<contract>__<Category Name>'
    Train split format: '<contract>__<Category Name>_<index>'  (e.g. '..__Parties_0')
    """
    tail = qas_id.rsplit("__", 1)[-1]
    return re.sub(r"_\d+$", "", tail)


def _stratified_sample(contracts: list[dict], buckets: list[tuple], n_per_bucket: int, seed: int) -> list[dict]:
    """Sample up to n_per_bucket contracts from each length bucket."""
    rng = np.random.default_rng(seed)
    selected = []
    for lo, hi in buckets:
        bucket = [c for c in contracts if lo <= len(c["text"]) < hi]
        n = min(n_per_bucket, len(bucket))
        if n > 0:
            idxs = rng.choice(len(bucket), size=n, replace=False)
            selected.extend(bucket[i] for i in sorted(idxs))
    return selected


def load_cuad_entries(
    split: str,
    categories: list[str] | None,
    n_per_bucket: int,
    seed: int,
) -> list[dict]:
    """
    Load CUAD data as a flat list of entry dicts.
    Applies stratified sampling by contract text length.
    """
    filename = "test.json" if split == "test" else "train_separate_questions.json"
    path = DATA_DIR / "cuad" / filename
    with open(path) as f:
        raw = json.load(f)

    # Deduplicate by title; one entry per contract
    seen: set[str] = set()
    contracts = []
    for article in raw["data"]:
        title = article["title"].strip()
        if title in seen:
            continue
        seen.add(title)
        contracts.append({
            "title": title,
            "text":  article["paragraphs"][0]["context"].strip(),
            "qas":   article["paragraphs"][0]["qas"],
        })

    contracts = _stratified_sample(contracts, LENGTH_BUCKETS, n_per_bucket, seed)
    print(f"[CUAD/{split}] {len(contracts)} contracts sampled across {len(LENGTH_BUCKETS)} length buckets")

    entries = []
    for contract in contracts:
        for qa in contract["qas"]:
            if categories is not None and _extract_cuad_category(qa["id"]) not in categories:
                continue
            entries.append({
                "document":      "cuad",
                "title":         contract["title"],
                "text":          contract["text"],
                "qas_id":        qa["id"],
                "question":      qa["question"],
                "answers":       qa["answers"],
                "is_impossible": qa["is_impossible"],
            })

    print(f"[CUAD/{split}] {len(entries)} QA entries after category filter")
    return entries


def load_squad_entries(split: str, num_paragraphs: int, seed: int) -> list[dict]:
    """
    Load SQuAD data as a flat list of entry dicts.
    Samples num_paragraphs paragraphs at random.
    """
    filename = "test-v2.0.json" if split == "test" else "train-v2.0.json"
    path = DATA_DIR / "SQuAD" / filename
    with open(path) as f:
        raw = json.load(f)

    all_paragraphs = [
        {"title": article["title"], "text": para["context"], "qas": para["qas"]}
        for article in raw["data"]
        for para in article["paragraphs"]
    ]

    rng = np.random.default_rng(seed)
    if num_paragraphs < len(all_paragraphs):
        idxs = rng.choice(len(all_paragraphs), size=num_paragraphs, replace=False)
        all_paragraphs = [all_paragraphs[i] for i in sorted(idxs)]
    print(f"[SQuAD/{split}] {len(all_paragraphs)} paragraphs sampled")

    entries = []
    for para in all_paragraphs:
        for qa in para["qas"]:
            entries.append({
                "document":      "squad",
                "title":         para["title"],
                "text":          para["text"],
                "qas_id":        qa["id"],
                "question":      qa["question"],
                "answers":       qa.get("answers", []),
                "is_impossible": qa["is_impossible"],
            })

    print(f"[SQuAD/{split}] {len(entries)} QA entries")
    return entries


# ── MAIN ───────────────────────────────────────────────────────────────────────

def main() -> None:
    entries: list[dict] = []
    if "cuad" in DATASETS:
        entries.extend(load_cuad_entries(CUAD_SPLIT, CUAD_CATEGORIES, NUM_CONTRACTS_PER_BUCKET, SEED))
    if "squad" in DATASETS:
        entries.extend(load_squad_entries(SQUAD_SPLIT, NUM_SQUAD_PARAGRAPHS, SEED))

    print(f"\nTotal entries: {len(entries)}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(entries, f, indent=2)
    print(f"Wrote {len(entries)} entries → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
