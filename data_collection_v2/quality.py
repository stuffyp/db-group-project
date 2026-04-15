"""
Pure quality scoring functions for the data collection pipeline.

No file I/O. Imported and called inline by collect.py immediately after
each operator response so quality is written into the JSONL row directly.
"""

from collections import Counter


def token_f1(prediction: str, ground_truth_answers: list[str]) -> float:
    """Max token-level F1 between prediction and any ground truth answer string."""
    if not prediction:
        return 0.0
    pred_tokens = prediction.lower().split()
    if not pred_tokens:
        return 0.0
    best_f1 = 0.0
    for gt in ground_truth_answers:
        gt_tokens = gt.lower().split()
        if not gt_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gt_tokens)
        num_common = sum(common.values())
        if num_common == 0:
            continue
        precision = num_common / len(pred_tokens)
        recall = num_common / len(gt_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        best_f1 = max(best_f1, f1)
    return best_f1


def score_convert(answer: dict | None, answers: list[dict], is_impossible: bool) -> float:
    """
    Compute quality for a Convert row.

    answer:       {"answer": "<text>"} dict from RecordOpStats, or None
    answers:      list of {"text": str, "answer_start": int} from ground truth entry
    is_impossible: whether the question has no answer in the document
    """
    prediction = ""
    if isinstance(answer, dict):
        raw = answer.get("answer")
        if raw is not None:
            prediction = str(raw).strip()

    if is_impossible or not answers:
        # Correct behaviour: return nothing for an unanswerable question
        return 1.0 if not prediction else 0.0

    gold_texts = [a["text"] for a in answers if a.get("text")]
    return token_f1(prediction, gold_texts)


def score_filter(passed_operator: bool, is_impossible: bool) -> float:
    """1.0 if the filter decision matches ground truth, 0.0 otherwise."""
    return 1.0 if bool(passed_operator) == (not is_impossible) else 0.0
