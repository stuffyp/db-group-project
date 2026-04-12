# CUAD Dataset

Source: [TheAtticusProject/cuad](https://github.com/TheAtticusProject/cuad)

The Contract Understanding Atticus Dataset (CUAD) contains 510 commercial legal contracts manually annotated across 41 clause categories. This directory holds the two files needed for cost model data collection.

---

## Files

| File | Size | Contracts | QAs |
|------|------|-----------|-----|
| `test.json` | 7 MB | 102 | 4,182 |
| `train_separate_questions.json` | 33 MB | 408 | 22,450 |

---

## Data Model

Both files share the same SQuAD-style schema:

```
{
  "version": "aok_v1.0",
  "data": [ <ContractEntry>, ... ]
}
```

### ContractEntry

```
{
  "title": str,           // Contract filename, e.g. "LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT"
  "paragraphs": [         // Always exactly 1 element
    {
      "context": str,     // Full contract text (plain text, 645–338K chars, median ~26K)
      "qas": [ <QA>, ... ]
    }
  ]
}
```

### QA (Question-Answer pair)

```
{
  "id": str,            // Unique ID encoding contract + category, e.g.:
                        // "LohaCompanyltd_...__Document Name"
  "question": str,      // Always: 'Highlight the parts (if any) of this contract
                        //  related to "<Category>" that should be reviewed by a lawyer.'
  "is_impossible": bool,// True if the clause is absent from this contract (~70% in test, ~50% in train)
  "answers": [          // Empty list when is_impossible=True
    {
      "text": str,      // Verbatim span extracted from context
      "answer_start": int  // Character offset of the span in context
    }
  ]
}
```

### 41 Clause Categories

Each contract has one QA per category. Categories cover:

| Group | Categories |
|-------|-----------|
| Dates | Agreement Date, Effective Date, Expiration Date, Renewal Term, Notice Period to Terminate Renewal |
| Restrictions | Non-Compete, Exclusivity, No-Solicit of Customers, Competitive Restriction Exception, No-Solicit of Employees, Non-Disparagement |
| Control | Change of Control, Anti-Assignment |
| Licensing | License Grant, Non-Transferable License, Affiliate License-Licensor, Affiliate License-Licensee, Unlimited/All-You-Can-Eat-License, Irrevocable or Perpetual License, Source Code Escrow |
| Liability | Uncapped Liability, Cap on Liability, Liquidated Damages |
| Post-Term | Post-Termination Services, Audit Rights |
| Other | Document Name, Parties, Governing Law, Most Favored Nation, Termination for Convenience, Rofr/Rofo/Rofn, Revenue/Profit Sharing, Price Restrictions, Minimum Commitment, Volume Restriction, IP Ownership Assignment, Joint IP Ownership, Warranty Duration, Insurance, Covenant Not to Sue, Third Party Beneficiary |

---

## Key Statistics

### `test.json`
- 102 contracts, 4,182 QAs (always 41 per contract)
- Contract length: min 645 / median 25,657 / mean 46,848 / max 300,768 chars
- 70% of clauses are absent (`is_impossible=True`)

### `train_separate_questions.json`
- 408 contracts, 22,450 QAs (41–112 per contract due to duplicate/variant questions)
- Contract length: min 1,081 / mean 53,992 / max 338,211 chars
- 50% of clauses are absent (`is_impossible=True`)

---

## Usage for Cost Model Data Collection

For running Palimpzest ConvertOp / FilterOp queries, each contract maps to one document:

- **document text** → `paragraphs[0]["context"]` *(str)* — the full plain-text contract body
- **question** → `qas[*]["question"]` *(str)* — always in the form `'Highlight the parts (if any) of this contract related to "<Category>" that should be reviewed by a lawyer.'`, one question per clause category
- **quality ground truth** → `qas[*]["answers"]` *(list[dict])* — list of `{"text": str, "answer_start": int}` spans extracted verbatim from the contract; empty list when the clause is absent. Used by `CUADDataset` in `abacus-research/cuad_data_loader.py` to score model output.
- **answerability label** → `qas[*]["is_impossible"]` *(bool)* — `True` when the clause category does not appear in the contract (~70% in test, ~50% in train); useful for FilterOp selectivity experiments

Use `test.json` for query execution (held-out) and `train_separate_questions.json` as the validation set for quality scoring.
