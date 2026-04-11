# Data Collection

Scripts for generating the CUAD training dataset for the learned cost model.
The workflow is two steps: **collect** execution stats by running live Palimpzest
queries, then **flatten** those stats into a training CSV.

```
collect_cuad_data.py  →  runs/experiment__stats.json  →  flatten_stats.py  →  training_data.csv
```

---

## Prerequisites

**API keys** — set at least one in your environment (or in a `.env` file at the repo root):

```bash
export OPENAI_API_KEY=sk-...
export TOGETHER_API_KEY=...      # for Llama / DeepSeek models
export ANTHROPIC_API_KEY=...     # for Claude models
```

**Install** the project from the repo root:

```bash
pip install -e .
```

**Data** — the CUAD files must exist at `data/cuad/`:

```
data/cuad/test.json                      # 102 contracts (use for collection)
data/cuad/train_separate_questions.json  # 408 contracts (use for quality scoring later)
```

---

## Step 1 — Collect: `collect_cuad_data.py`

Runs a Palimpzest operator over CUAD contracts and saves a raw stats JSON
per experiment run under `runs/`.

```
python data_collection/collect_cuad_data.py [flags]
```

### Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--operator` | *(required)* | Operator to run: `convert` or `filter` (or any registered custom operator) |
| `--categories` | `all` | Comma-separated CUAD category names, or `all` for all 41 |
| `--models` | `gpt-4o-mini` | Comma-separated model names (see table below) |
| `--split` | `test` | CUAD split to use: `test` (102 contracts) or `train` (408 contracts) |
| `--num-contracts` | all | Number of contracts to sample from the split |
| `--seed` | `42` | Random seed for contract sampling |
| `--output-dir` | `data_collection/runs/` | Directory to write stats JSON files |
| `--verbose` | off | Enable verbose Palimpzest output |

### Available models

| CLI name | Model |
|----------|-------|
| `gpt-4o` | GPT-4o (2024-08-06) |
| `gpt-4o-mini` | GPT-4o-mini (2024-07-18) |
| `gpt-4.1` | GPT-4.1 |
| `gpt-4.1-mini` | GPT-4.1-mini |
| `gpt-4.1-nano` | GPT-4.1-nano |
| `llama-3.1-8b` | Llama 3.1 8B (TogetherAI) |
| `llama-3.3-70b` | Llama 3.3 70B (TogetherAI) |
| `deepseek-r1-1.5b` | DeepSeek-R1 1.5B (TogetherAI) |
| `claude-3.5-haiku` | Claude 3.5 Haiku |
| `claude-4.5-haiku` | Claude 4.5 Haiku |

### Examples

```bash
# ConvertOp: extract 3 clause categories from 10 contracts using gpt-4o-mini
python data_collection/collect_cuad_data.py \
    --operator convert \
    --categories "Non-Compete,License Grant,Parties" \
    --num-contracts 10 \
    --models gpt-4o-mini

# ConvertOp: all 41 categories, all 102 test contracts, two models
python data_collection/collect_cuad_data.py \
    --operator convert \
    --categories all \
    --models "gpt-4o-mini,llama-3.1-8b"

# FilterOp: one category, 20 contracts, one model
# (FilterOp automatically runs one category at a time so stats are
#  recorded for every contract regardless of pass/fail)
python data_collection/collect_cuad_data.py \
    --operator filter \
    --categories "Non-Compete" \
    --num-contracts 20 \
    --models gpt-4o-mini

# FilterOp: sweep all categories across two models
python data_collection/collect_cuad_data.py \
    --operator filter \
    --categories all \
    --models "gpt-4o-mini,gpt-4o"
```

### Output

One JSON file per (operator, model, category) run, saved to `--output-dir`:

```
runs/convert__gpt-4o-mini__Non-Compete_License-Grant_Parties__seed42__stats.json
runs/filter__gpt-4o-mini__Non-Compete__seed42__stats.json
runs/filter__gpt-4o-mini__License-Grant__seed42__stats.json
```

Each file contains the full Palimpzest `ExecutionStats` tree (nested
`sentinel_plan_stats` and `plan_stats`), which includes a `RecordOpStats`
object for every (document, operator) pair that was executed.

---

## Step 2 — Flatten: `flatten_stats.py`

Walks all `*__stats.json` files in a runs directory and extracts one row
per `RecordOpStats` into a flat training CSV.

```bash
# Flatten all runs from the default directory
python data_collection/flatten_stats.py

# Custom input/output paths
python data_collection/flatten_stats.py \
    --runs-dir data_collection/runs/ \
    --output data_collection/training_data.csv
```

### Output columns

| Column | Description |
|--------|-------------|
| `exp_name` | Experiment name (encodes operator/model/category/seed) |
| `operator` | `convert` or `filter` |
| `model_name` | Model used (e.g. `gpt-4o-mini`) |
| `category` | CUAD clause category |
| `seed` | Random seed |
| `record_id` | Internal Palimpzest record ID |
| `contract_id` | CUAD contract identifier |
| `op_name` | Physical operator name |
| `input_text_tokens` | Input tokens sent to the LLM |
| `output_text_tokens` | Output tokens returned by the LLM |
| `cache_read_tokens` | Tokens served from prompt cache |
| `cache_creation_tokens` | Tokens written to prompt cache |
| `num_output_fields` | Number of fields extracted (ConvertOp only) |
| `filter_str` | Natural-language filter condition (FilterOp only) |
| `cost_per_record` | **Target label** — USD cost for this record |
| `time_per_record` | **Target label** — wall-clock seconds for this record |
| `quality` | **Target label** — quality score (None until quality scoring is added) |
| `passed_operator` | **Target label** — True/False (FilterOp selectivity) |
| `llm_call_duration_secs` | Time inside the LLM API call |
| `fn_call_duration_secs` | Time in UDF/external call |
| `total_llm_calls` | Number of LLM calls made |

---

## Adding a New Operator

1. Open [collect_cuad_data.py](collect_cuad_data.py) and write a builder function:

```python
def build_myop_query(dataset, categories: list[dict]):
    # dataset is a CUADDataset; categories is a list of {"name": ..., "desc": ...}
    # return a Palimpzest query chain
    return dataset.my_new_operator(...)
```

2. Register it in `OPERATOR_BUILDERS`:

```python
OPERATOR_BUILDERS["myop"] = build_myop_query
```

3. Run it:

```bash
python data_collection/collect_cuad_data.py --operator myop --categories all --models gpt-4o-mini
```

The `flatten_stats.py` script requires no changes — it walks the standard
`RecordOpStats` tree regardless of operator type.
