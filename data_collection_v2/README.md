# Data Collection Pipeline

Collects LLM operator execution statistics (tokens, cost, latency, quality) from CUAD and SQuAD datasets. The output is a CSV used to train a learned cost model for Palimpzest.

## Prerequisites

- Python environment with Palimpzest installed (`pip install -e .` from repo root)
- `OPENAI_API_KEY` set in your environment
- CUAD data at `data/cuad/test.json` (or `train_separate_questions.json`)
- SQuAD data at `data/SQuAD/test-v2.0.json` (or `train-v2.0.json`)

## Workflow

```
python sample.py      # Step 1: sample entries → artifacts/learned_cost_model/raw/entries.json
python collect.py     # Step 2: run operators → artifacts/learned_cost_model/raw/runs/*.jsonl
python flatten.py     # Step 3: flatten to CSV → artifacts/learned_cost_model/raw/training_data.csv
```

---

## Step 1: `sample.py` — Sample entries

Loads CUAD and/or SQuAD, applies stratified sampling, and writes `entries.json`. No API calls — inspect this file before spending money.

**Configure** by editing the constants at the top of `sample.py`:

| Constant | Default | Description |
|---|---|---|
| `DATASETS` | `["cuad"]` | `"cuad"`, `"squad"`, or both |
| `CUAD_SPLIT` | `"test"` | `"test"` or `"train"` |
| `CUAD_CATEGORIES` | 10 categories | List of category names, or `None` for all 41 |
| `NUM_CONTRACTS_PER_BUCKET` | `10` | Contracts per length bucket (5 buckets → 50 contracts) |
| `SEED` | `42` | Random seed for reproducibility |
| `SQUAD_SPLIT` | `"test"` | `"test"` or `"train"` |
| `NUM_SQUAD_PARAGRAPHS` | `100` | Number of paragraphs to sample |

```bash
python sample.py
# → artifacts/learned_cost_model/raw/entries.json  (inspect before running collect.py)
```

---

## Step 2: `collect.py` — Execute operators

Reads `entries.json` and runs LLM operators for each `(entry, operator, model)` combination. Quality is scored inline immediately after each LLM response. Output is append-only — re-running skips already-processed entries.

**Available models:** `gpt-4o`, `gpt-4o-mini`, `gpt-4.1`, `gpt-4.1-mini`, `gpt-4.1-nano`, `gpt-5`, `gpt-5.2`

**CLI:**
```bash
# Use defaults (both operators, gpt-4o-mini + gpt-4.1-nano)
python collect.py

# Single model, single operator
python collect.py --models gpt-4o-mini --ops LLMConvertBonded

# All options
python collect.py \
  --entries artifacts/learned_cost_model/raw/entries.json \
  --ops LLMConvertBonded LLMFilter \
  --models gpt-4o-mini gpt-4.1-nano \
  --output-dir artifacts/learned_cost_model/raw/runs/
```

Output: `artifacts/learned_cost_model/raw/runs/{operator}__{model}.jsonl` — one JSON object per line.

---

## Step 3: `flatten.py` — Flatten to CSV

Reads all `*.jsonl` files in the runs directory and produces a single CSV.

```bash
# Use defaults (reads runs/, writes training_data.csv)
python flatten.py

# Custom paths
python flatten.py \
  --runs-dir artifacts/learned_cost_model/raw/runs/ \
  --output artifacts/learned_cost_model/raw/training_data.csv
```

---

## Output columns

| Column | Type | Description |
|---|---|---|
| `physical_op_type` | str | `"LLMConvertBonded"` or `"LLMFilter"` |
| `model` | str | Model name |
| `record_id` | str | Unique record identifier |
| `document` | str | `"cuad"` or `"squad"` |
| `title` | str | Contract filename or article title |
| `qas_id` | str | QA pair ID |
| `is_impossible` | bool | Whether the question is unanswerable |
| `input_text_tokens` | float | Input tokens consumed |
| `output_text_tokens` | float | Output tokens produced |
| `cost_per_record` | float | USD cost |
| `time_per_record` | float | Wall-clock seconds |
| `llm_call_duration_secs` | float | LLM API call time |
| `quality` | float | Score in [0, 1] vs ground truth |
| `passed_operator` | bool | Whether record passed filter (Filter only) |
| `answer` | dict | Raw LLM output (Convert only) |
| `cache_read_tokens` | float | Tokens served from prompt cache |
| `cache_creation_tokens` | float | Tokens written to prompt cache |

The feature engineer can join on `(document, title, qas_id)` to pull source text from the raw CUAD/SQuAD JSON files.

---

## Learned cost-model training

This directory now stops at collection and flattening. The project-owned
training, reporting, audit, and optimizer benchmark code lives in
`src/learned_cost_model`.

---

## Quality scoring

Quality is computed inline during collection — no post-processing step needed.

- **ConvertOp**: token-level F1 between the LLM's answer and ground truth spans. For `is_impossible=True`, quality is `1.0` if the LLM returns empty/null, `0.0` otherwise.
- **FilterOp**: `1.0` if `passed_operator == (not is_impossible)`, else `0.0`.

---

## File structure

```
data_collection_v2/
    sample.py           # Step 1: sample entries.json
    collect.py          # Step 2: run operators, score quality inline
    flatten.py          # Step 3: flatten JSONL → CSV
    models.py           # Pydantic schemas and operator factory functions
    quality.py          # Pure scoring functions (imported by collect.py)
    test/               # Tests and test data

artifacts/learned_cost_model/raw/
    entries.json        # Produced by sample.py (gitignored)
    runs/               # Produced by collect.py (gitignored)
    training_data.csv   # Produced by flatten.py (gitignored)
```

---

## Running tests

Tests require `OPENAI_API_KEY` (they make real API calls).

```bash
cd data_collection_v2/test

# Integration tests for collect.py (makes API calls, saves to test_runs/)
pytest test_collect.py -v

# Unit tests for flatten.py (reads from test_runs/, no API calls)
pytest test_flatten.py -v
