"""
Data collection script for building the CUAD cost model training dataset.

Runs a selected Palimpzest operator (ConvertOp, FilterOp, or a custom
registered operator) over CUAD contracts and saves raw per-document
execution statistics (RecordOpStats) for use in training the learned
cost model.

USAGE
-----
# ConvertOp: extract 3 clause categories from 10 contracts with gpt-4o-mini
    python collect_cuad_data.py \\
        --operator convert \\
        --categories "Non-Compete,License Grant,Parties" \\
        --num-contracts 10 \\
        --models gpt-4o-mini \\
        --output-dir runs/

# FilterOp: all categories on all contracts, two models
    python collect_cuad_data.py \\
        --operator filter \\
        --categories all \\
        --models "gpt-4o-mini,llama-3.1-8b" \\
        --output-dir runs/

ADDING A NEW OPERATOR
---------------------
1. Write: def build_myop_query(dataset, categories: list[dict]) -> pz query
2. Register: OPERATOR_BUILDERS["myop"] = build_myop_query
3. Run with: --operator myop
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import palimpzest as pz
from palimpzest.constants import Model

# ── Paths ─────────────────────────────────────────────────────────────────────
CUAD_DATA_DIR = ROOT / "data" / "cuad"

# ── All 41 CUAD categories ────────────────────────────────────────────────────
ALL_CATEGORIES = [
    {"name": "Document Name",                    "desc": "The name of the contract"},
    {"name": "Parties",                          "desc": "The two or more parties who signed the contract"},
    {"name": "Agreement Date",                   "desc": "The date of the contract"},
    {"name": "Effective Date",                   "desc": "The date when the contract is effective"},
    {"name": "Expiration Date",                  "desc": "On what date will the contract's initial term expire?"},
    {"name": "Renewal Term",                     "desc": "What is the renewal term after the initial term expires?"},
    {"name": "Notice Period to Terminate Renewal","desc": "What is the notice period required to terminate renewal?"},
    {"name": "Governing Law",                    "desc": "Which state/country's law governs the interpretation of the contract?"},
    {"name": "Most Favored Nation",              "desc": "Is there a most-favored-nation pricing clause?"},
    {"name": "Non-Compete",                      "desc": "Is there a restriction on the ability of a party to compete with the counterparty?"},
    {"name": "Exclusivity",                      "desc": "Is there an exclusive dealing commitment with the counterparty?"},
    {"name": "No-Solicit of Customers",          "desc": "Is a party restricted from soliciting customers of the counterparty?"},
    {"name": "Competitive Restriction Exception","desc": "Are there exceptions or carveouts to Non-Compete or Exclusivity clauses?"},
    {"name": "No-Solicit of Employees",          "desc": "Is there a restriction on soliciting or hiring employees from the counterparty?"},
    {"name": "Non-Disparagement",                "desc": "Is there a requirement on a party not to disparage the counterparty?"},
    {"name": "Termination for Convenience",      "desc": "Can a party terminate this contract without cause?"},
    {"name": "Rofr/Rofo/Rofn",                  "desc": "Is there a right of first refusal, right of first offer or right of first negotiation?"},
    {"name": "Change of Control",                "desc": "Does a party have the right to terminate upon a change of control?"},
    {"name": "Anti-Assignment",                  "desc": "Is consent or notice required if the contract is assigned to a third party?"},
    {"name": "Revenue/Profit Sharing",           "desc": "Is one party required to share revenue or profit with the counterparty?"},
    {"name": "Price Restrictions",               "desc": "Is there a restriction on the ability of a party to raise or reduce prices?"},
    {"name": "Minimum Commitment",               "desc": "Is there a minimum order size or minimum amount per-time period?"},
    {"name": "Volume Restriction",               "desc": "Is there a fee increase or consent requirement if usage exceeds a threshold?"},
    {"name": "IP Ownership Assignment",          "desc": "Does intellectual property created by one party become property of the counterparty?"},
    {"name": "Joint IP Ownership",               "desc": "Is there joint or shared ownership of intellectual property?"},
    {"name": "License Grant",                    "desc": "Does the contract contain a license granted by one party to its counterparty?"},
    {"name": "Non-Transferable License",         "desc": "Does the contract limit the ability to transfer the license to a third party?"},
    {"name": "Affiliate License-Licensor",       "desc": "Does the contract contain a license grant by affiliates of the licensor?"},
    {"name": "Affiliate License-Licensee",       "desc": "Does the contract contain a license grant to affiliates of the licensee?"},
    {"name": "Unlimited/All-You-Can-Eat-License","desc": "Is there an unlimited or all-you-can-eat usage license?"},
    {"name": "Irrevocable or Perpetual License", "desc": "Does the contract contain a license grant that is irrevocable or perpetual?"},
    {"name": "Source Code Escrow",               "desc": "Is one party required to deposit its source code into escrow?"},
    {"name": "Post-Termination Services",        "desc": "Is a party subject to obligations after the termination of the contract?"},
    {"name": "Audit Rights",                     "desc": "Does a party have the right to audit the books or locations of the counterparty?"},
    {"name": "Uncapped Liability",               "desc": "Is a party's liability uncapped upon the breach of its obligation?"},
    {"name": "Cap on Liability",                 "desc": "Does the contract include a cap on liability upon the breach of an obligation?"},
    {"name": "Liquidated Damages",               "desc": "Does the contract contain a liquidated damages or termination fee clause?"},
    {"name": "Warranty Duration",                "desc": "What is the duration of any warranty against defects or errors?"},
    {"name": "Insurance",                        "desc": "Is there a requirement for insurance maintained by one party for the other?"},
    {"name": "Covenant Not to Sue",              "desc": "Is a party restricted from contesting the counterparty's IP ownership?"},
    {"name": "Third Party Beneficiary",          "desc": "Is there a non-contracting party who is a beneficiary to clauses in the contract?"},
]

CATEGORY_NAMES = [c["name"] for c in ALL_CATEGORIES]
CATEGORY_BY_NAME = {c["name"]: c for c in ALL_CATEGORIES}

# ── Model registry ────────────────────────────────────────────────────────────
# Maps CLI-friendly names to Model constants.
# Add new models here as they become available.
MODEL_REGISTRY: dict[str, Model] = {
    "gpt-4o":            Model.GPT_4o,
    "gpt-4o-mini":       Model.GPT_4o_MINI,
    "gpt-4.1":           Model.GPT_4_1,
    "gpt-4.1-mini":      Model.GPT_4_1_MINI,
    "gpt-4.1-nano":      Model.GPT_4_1_NANO,
    "llama-3.1-8b":      Model.LLAMA3_1_8B,
    "llama-3.3-70b":     Model.LLAMA3_3_70B,
    "deepseek-r1-1.5b":  Model.DEEPSEEK_R1_DISTILL_QWEN_1_5B,
    "claude-3.5-haiku":  Model.CLAUDE_3_5_HAIKU,
    "claude-4.5-haiku":  Model.CLAUDE_4_5_HAIKU,
}

# ── Dataset ───────────────────────────────────────────────────────────────────

def _load_raw_cuad(split: str) -> list[dict]:
    """Load CUAD JSON and return a flat list of unique contracts."""
    filename = "test.json" if split == "test" else "train_separate_questions.json"
    path = CUAD_DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"CUAD data not found at {path}. "
            "Make sure data/cuad/ contains test.json and train_separate_questions.json."
        )
    with open(path) as f:
        raw = json.load(f)

    # De-duplicate: one entry per unique contract title
    seen: set[str] = set()
    contracts = []
    for article in raw["data"]:
        title = article["title"].strip()
        if title in seen:
            continue
        seen.add(title)
        context = article["paragraphs"][0]["context"].strip()
        contract_id = article["paragraphs"][0]["qas"][0]["id"]
        contracts.append({"contract_id": contract_id, "title": title, "contract": context})
    return contracts


class CUADDataset(pz.IterDataset):
    """Palimpzest dataset wrapping a list of CUAD contracts."""

    def __init__(self, contracts: list[dict]):
        schema = [
            {"name": "contract_id", "type": str,  "desc": "Unique contract identifier"},
            {"name": "title",       "type": str,  "desc": "Contract filename / title"},
            {"name": "contract",    "type": str,  "desc": "Full contract text"},
        ]
        super().__init__(id="cuad", schema=schema)
        self._contracts = contracts

    def __len__(self) -> int:
        return len(self._contracts)

    def __getitem__(self, idx: int) -> dict:
        return self._contracts[idx]


def load_dataset(split: str, num_contracts: int | None, seed: int) -> CUADDataset:
    contracts = _load_raw_cuad(split)
    if num_contracts is not None and num_contracts < len(contracts):
        rng = np.random.default_rng(seed=seed)
        indices = rng.choice(len(contracts), size=num_contracts, replace=False)
        contracts = [contracts[i] for i in sorted(indices)]
    return CUADDataset(contracts)


# ── Operator builders ─────────────────────────────────────────────────────────
# Each builder receives a CUADDataset and the resolved list of category dicts,
# and returns a Palimpzest query (dataset chain).
#
# To add a new operator:
#   1. def build_myop_query(dataset, categories): ...
#   2. OPERATOR_BUILDERS["myop"] = build_myop_query

def build_convert_query(dataset, categories: list[dict]):
    """
    ConvertOp — extract text spans for each category in a single LLM call.
    All requested categories are bundled into one sem_map.
    """
    cols = [
        {
            "name": cat["name"],
            "type": list[str],
            "desc": (
                f"Extract verbatim text spans (if any) from the contract corresponding to: "
                f"{cat['desc']}. Return an empty list if no such clause exists."
            ),
        }
        for cat in categories
    ]
    return dataset.sem_map(cols, depends_on=["contract"])


def build_filter_query(dataset, categories: list[dict]):
    """
    FilterOp — one filter per category, chained sequentially.

    Note: for data collection, pass a single category at a time so every
    contract's RecordOpStats is captured regardless of whether it passes.
    When multiple categories are given, filters are chained (AND semantics).
    """
    for cat in categories:
        filter_str = (
            f"Does this contract contain a '{cat['name']}' clause? "
            f"({cat['desc']})"
        )
        dataset = dataset.sem_filter(filter_str)
    return dataset


# Register operators here. Keys become valid --operator values.
OPERATOR_BUILDERS: dict[str, callable] = {
    "convert": build_convert_query,
    "filter":  build_filter_query,
}


# ── Runner ────────────────────────────────────────────────────────────────────

def run_single(
    operator: str,
    categories: list[dict],
    dataset: CUADDataset,
    model: Model,
    model_name: str,
    split: str,
    seed: int,
    output_dir: Path,
    verbose: bool,
) -> None:
    """Run one (operator, model) combination and save raw execution stats."""
    builder = OPERATOR_BUILDERS[operator]
    query = builder(dataset, categories)

    category_tag = (
        "all" if len(categories) == len(ALL_CATEGORIES)
        else "_".join(c["name"].replace(" ", "-").replace("/", "-") for c in categories)
    )
    exp_name = f"{operator}__{model_name}__{category_tag}__seed{seed}"

    config = pz.QueryProcessorConfig(
        # Use all-sampling sentinel so every document is processed in the
        # sentinel phase, giving us RecordOpStats for the full corpus.
        sentinel_execution_strategy="all",
        execution_strategy="parallel",
        optimizer_strategy="pareto",
        available_models=[model],
        # Disable operator variants we don't need for data collection.
        allow_bonded_query=False,
        allow_critic=False,
        allow_mixtures=False,
        allow_rag_reduction=False,
        max_workers=16,
        sample_budget=len(dataset) * 10,  # generous budget: all records
        seed=seed,
        exp_name=exp_name,
        verbose=verbose,
        progress=True,
    )

    print(f"\n[{exp_name}] Starting execution ...")
    results = query.optimize_and_run(config=config)
    print(f"[{exp_name}] Done.")

    # ── Save raw execution stats ──────────────────────────────────────────────
    out_path = output_dir / f"{exp_name}__stats.json"
    stats_dict = results.execution_stats.to_json()
    with open(out_path, "w") as f:
        json.dump(stats_dict, f, indent=2)
    print(f"[{exp_name}] Stats saved → {out_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Collect CUAD execution stats for cost model training.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    p.add_argument(
        "--operator",
        required=True,
        choices=list(OPERATOR_BUILDERS.keys()),
        help="Which operator to run. Add new operators via OPERATOR_BUILDERS.",
    )
    p.add_argument(
        "--categories",
        default="all",
        help=(
            'Comma-separated list of CUAD category names, or "all" for all 41. '
            'Example: "Non-Compete,License Grant,Parties"'
        ),
    )
    p.add_argument(
        "--models",
        default="gpt-4o-mini",
        help=(
            f'Comma-separated model names. Available: {", ".join(MODEL_REGISTRY)}. '
            'Example: "gpt-4o-mini,llama-3.1-8b"'
        ),
    )
    p.add_argument(
        "--split",
        default="test",
        choices=["test", "train"],
        help="Which CUAD split to use (default: test).",
    )
    p.add_argument(
        "--num-contracts",
        default=None,
        type=int,
        help="Number of contracts to sample (default: all contracts in the split).",
    )
    p.add_argument(
        "--seed",
        default=42,
        type=int,
        help="Random seed for contract sampling (default: 42).",
    )
    p.add_argument(
        "--output-dir",
        default=str(Path(__file__).parent / "runs"),
        help="Directory to write stats JSON files (default: data_collection/runs/).",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose Palimpzest output.",
    )
    return p.parse_args()


def resolve_categories(categories_arg: str) -> list[dict]:
    if categories_arg.strip().lower() == "all":
        return ALL_CATEGORIES
    names = [n.strip() for n in categories_arg.split(",")]
    resolved = []
    for name in names:
        if name not in CATEGORY_BY_NAME:
            raise ValueError(
                f"Unknown category '{name}'. Valid names:\n  "
                + "\n  ".join(CATEGORY_NAMES)
            )
        resolved.append(CATEGORY_BY_NAME[name])
    return resolved


def resolve_models(models_arg: str) -> list[tuple[str, Model]]:
    names = [n.strip() for n in models_arg.split(",")]
    resolved = []
    for name in names:
        if name not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model '{name}'. Available models:\n  "
                + "\n  ".join(MODEL_REGISTRY)
            )
        resolved.append((name, MODEL_REGISTRY[name]))
    return resolved


def main() -> None:
    args = parse_args()

    categories = resolve_categories(args.categories)
    models = resolve_models(args.models)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Operator  : {args.operator}")
    print(f"Categories: {[c['name'] for c in categories]}")
    print(f"Models    : {[m[0] for m in models]}")
    print(f"Split     : {args.split}")
    print(f"Contracts : {args.num_contracts or 'all'}")
    print(f"Seed      : {args.seed}")
    print(f"Output    : {output_dir}")

    # Load contracts once; re-use across models.
    dataset = load_dataset(args.split, args.num_contracts, args.seed)
    print(f"\nLoaded {len(dataset)} contracts from {args.split} split.")

    for model_name, model in models:
        # For FilterOp, run one category at a time so RecordOpStats are
        # captured for every contract regardless of pass/fail.
        if args.operator == "filter":
            for cat in categories:
                run_single(
                    operator=args.operator,
                    categories=[cat],
                    dataset=dataset,
                    model=model,
                    model_name=model_name,
                    split=args.split,
                    seed=args.seed,
                    output_dir=output_dir,
                    verbose=args.verbose,
                )
        else:
            run_single(
                operator=args.operator,
                categories=categories,
                dataset=dataset,
                model=model,
                model_name=model_name,
                split=args.split,
                seed=args.seed,
                output_dir=output_dir,
                verbose=args.verbose,
            )


if __name__ == "__main__":
    main()
