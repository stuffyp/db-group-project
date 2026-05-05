"""Quality scoring helpers for collected operator execution data."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any


ARTICLES = {"a", "an", "the"}
NULLISH_ANSWERS = {
    "",
    "none",
    "null",
    "n/a",
    "na",
    "not applicable",
    "not available",
    "no answer",
}


def _coerce_prediction(answer: Any) -> str:
    """Extract generated answer text from common RecordOpStats shapes."""
    if answer is None:
        return ""
    if isinstance(answer, dict):
        raw = answer.get("answer")
        return "" if raw is None else str(raw).strip()
    return str(answer).strip()


def normalize_answer(text: str | None) -> str:
    """SQuAD-style normalization: lowercase, remove punctuation/articles, fix spaces."""
    if text is None:
        return ""
    lowered = str(text).lower()
    no_punc = "".join(" " if ch in string.punctuation else ch for ch in lowered)
    tokens = [tok for tok in no_punc.split() if tok not in ARTICLES]
    return " ".join(tokens)


def _tokens(text: str | None) -> list[str]:
    return normalize_answer(text).split()


def _token_overlap(prediction: str, ground_truth: str) -> tuple[int, int, int]:
    pred_tokens = _tokens(prediction)
    gold_tokens = _tokens(ground_truth)
    if not pred_tokens or not gold_tokens:
        return 0, len(pred_tokens), len(gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    return sum(common.values()), len(pred_tokens), len(gold_tokens)


def token_f1(prediction: str, ground_truth_answers: list[str]) -> float:
    """Max normalized token-level F1 between prediction and any ground truth."""
    best_f1 = 0.0
    for gt in ground_truth_answers:
        num_common, pred_len, gold_len = _token_overlap(prediction, gt)
        if num_common == 0 or pred_len == 0 or gold_len == 0:
            continue
        precision = num_common / pred_len
        recall = num_common / gold_len
        best_f1 = max(best_f1, 2 * precision * recall / (precision + recall))
    return best_f1


def token_recall(prediction: str, ground_truth_answers: list[str]) -> float:
    """Max normalized token recall against any ground-truth answer."""
    best_recall = 0.0
    for gt in ground_truth_answers:
        num_common, _, gold_len = _token_overlap(prediction, gt)
        if gold_len:
            best_recall = max(best_recall, num_common / gold_len)
    return best_recall


def contains_gold_answer(prediction: str, ground_truth_answers: list[str]) -> bool:
    """Return whether the normalized prediction contains any normalized gold span."""
    normalized_prediction = normalize_answer(prediction)
    return any(
        bool(normalized_gold) and normalized_gold in normalized_prediction
        for normalized_gold in map(normalize_answer, ground_truth_answers)
    )


def is_nullish_answer(prediction: str | None) -> bool:
    """Return whether a prediction should count as abstaining on an unanswerable row."""
    normalized = normalize_answer(prediction)
    if normalized in NULLISH_ANSWERS:
        return True
    return bool(
        re.search(r"\b(cannot|can't|not able to)\s+answer\b", normalized)
        or "not provided" in normalized
        or "not specified" in normalized
        or "no information" in normalized
    )


def gold_texts_from_answers(answers: list[dict] | list[str]) -> list[str]:
    """Normalize either SQuAD-style answer dicts or raw strings into gold texts."""
    gold_texts: list[str] = []
    for answer in answers:
        text = answer.get("text") if isinstance(answer, dict) else answer
        if text:
            gold_texts.append(str(text))
    return gold_texts


def score_convert_strict(answer: Any, answers: list[dict] | list[str], is_impossible: bool) -> float:
    """SQuAD-style normalized token F1, with abstention handling for no-answer rows."""
    prediction = _coerce_prediction(answer)
    gold_texts = gold_texts_from_answers(answers)
    if is_impossible or not gold_texts:
        return 1.0 if is_nullish_answer(prediction) else 0.0
    return token_f1(prediction, gold_texts)


def score_convert_correctness(answer: Any, answers: list[dict] | list[str], is_impossible: bool) -> float:
    """Reward concise exact answers and verbose answers that contain the gold span."""
    prediction = _coerce_prediction(answer)
    gold_texts = gold_texts_from_answers(answers)
    if is_impossible or not gold_texts:
        return 1.0 if is_nullish_answer(prediction) else 0.0

    strict_f1 = token_f1(prediction, gold_texts)
    recall = token_recall(prediction, gold_texts)
    has_gold_span = contains_gold_answer(prediction, gold_texts)
    correctness = max(strict_f1, 0.9 if has_gold_span else 0.0, 0.75 * recall)

    best_gold_len = max(len(_tokens(gold)) for gold in gold_texts)
    pred_len = max(len(_tokens(prediction)), 1)
    extra_ratio = max(0.0, (pred_len - best_gold_len) / max(best_gold_len, 1))
    verbosity_penalty = min(0.15, 0.03 * extra_ratio) if has_gold_span and strict_f1 < 0.95 else 0.0

    return max(0.0, min(1.0, correctness - verbosity_penalty))


def score_convert(answer: dict | None, answers: list[dict], is_impossible: bool) -> float:
    """Backward-compatible convert score used during collection."""
    return score_convert_strict(answer, answers, is_impossible)


def score_filter(passed_operator: bool, is_impossible: bool) -> float:
    """Return 1.0 when the filter decision matches answerability, else 0.0."""
    return 1.0 if bool(passed_operator) == (not is_impossible) else 0.0

