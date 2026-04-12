# SQuAD Dataset

Source: [rajpurkar/SQuAD-explorer](https://github.com/rajpurkar/SQuAD-explorer)

The Stanford Question Answering Dataset (SQuAD) 2.0 contains reading-comprehension question-answer pairs drawn from Wikipedia articles. Each question is answerable from the associated passage or marked unanswerable (`is_impossible=True`), requiring models to distinguish between questions that can and cannot be answered from context. This directory holds the two files used for cost model data collection.

---

## Files

| File | Size | Articles | Paragraphs | QAs |
|------|------|----------|------------|-----|
| `test-v2.0.json` | 4.4 MB | 35 | 1,204 | 11,873 |
| `train-v2.0.json` | 42.1 MB | 442 | 19,035 | 130,319 |

---

## Data Model

Both files share the same schema:

```
{
  "version": "v2.0",
  "data": [ <Article>, ... ]
}
```

### Article

```
{
  "title": str,         // Wikipedia article title, e.g. "Harvard_University"
  "paragraphs": [ <Paragraph>, ... ]
}
```

### Paragraph

```
{
  "context": str,       // Passage text (169–4,063 chars, median ~700)
  "qas": [ <QA>, ... ]  // Multiple questions per passage
}
```

### QA (Question-Answer pair)

```
{
  "id": str,              // Unique 24-char hex ID, e.g. "56ddde6b9a695914005b9628"
  "question": str,        // Natural-language question about the passage
  "is_impossible": bool,  // True if the question cannot be answered from context
  "answers": [            // Empty list when is_impossible=True
    {
      "text": str,        // Verbatim span extracted from context
      "answer_start": int // Character offset of the span in context
    }
  ],
  "plausible_answers": [  // Only present when is_impossible=True
    {
      "text": str,        // A plausible but incorrect span from context
      "answer_start": int
    }
  ]
}
```

Answerable questions typically have multiple annotator answers (often identical spans); the canonical answer is any one of them.

### Topics

35 Wikipedia topics in the test set, covering a broad range of domains:

| Domain | Topics |
|--------|--------|
| History | Normans, Huguenot, Black Death, Yuan dynasty, French and Indian War, Imperialism |
| Science | Computational complexity theory, Oxygen, Steam engine, Geology, Prime number, Ctenophora, Immune system |
| Geography | Southern California, Amazon rainforest, Rhine, Warsaw, Jacksonville Florida, Fresno California, Victoria Australia |
| Society | Economic inequality, Civil disobedience, Private school, Islamism, European Union law |
| Organizations | Harvard University, University of Chicago, Scottish Parliament, IPCC, Sky UK |
| Technology | Packet switching, 1973 oil crisis, Construction, Pharmacy, Force |

---

## Key Statistics

### `test-v2.0.json`
- 35 articles, 1,204 paragraphs, 11,873 QAs
- Passage length: min 169 / median 711 / mean 802 / max 4,063 chars
- 50% of questions are unanswerable (`is_impossible=True`)

### `train-v2.0.json`
- 442 articles, 19,035 paragraphs, 130,319 QAs
- Passage length: min 151 / median 677 / mean 735 / max 3,706 chars
- 33% of questions are unanswerable (`is_impossible=True`)

---

## Usage for Cost Model Data Collection

For running Palimpzest ConvertOp / FilterOp queries, each paragraph maps to one document:
- **document text** → `context` *(str)* — the Wikipedia passage text
- **questions** → `qas[*]["question"]` *(str)* — natural-language question about the passage
- **quality ground truth** → `qas[*]["answers"]` *(list[dict])* — list of `{"text": str, "answer_start": int}` spans extracted verbatim from the passage; empty list when `is_impossible=True`. Used for scoring model-extracted answers.
- **answerability label** → `qas[*]["is_impossible"]` *(bool)* — `True` when the question cannot be answered from the passage (~50% in test, ~33% in train); useful for FilterOp selectivity experiments

Use `test-v2.0.json` for query execution (held-out) and `train-v2.0.json` as the validation set for quality scoring.
