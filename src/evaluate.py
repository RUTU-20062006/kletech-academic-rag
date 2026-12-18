"""Evaluation metrics (SQuAD F1, Recall@k, QA validator) for N1 RAG."""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path
from typing import Callable


ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(text: str) -> str:
    """Standard SQuAD normalization: lowercase, strip punctuation/articles/extra spaces."""
    lowered = text.lower()
    no_punct = "".join(ch for ch in lowered if ch not in set(string.punctuation))
    no_articles = ARTICLES_RE.sub(" ", no_punct)
    return " ".join(no_articles.split())


def compute_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level SQuAD F1 between one prediction and one gold string."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """Return 1.0 if normalized strings match exactly, else 0.0."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def score_qa_prediction(
    prediction: str,
    gold_answers: list[str],
    abstain_phrases: tuple[str, ...] = (
        "i don't know",
        "cannot answer",
        "not found in the documents",
        "not mentioned in the provided",
    ),
) -> dict[str, float]:
    """Score one prediction against a list of gold answers (supports unanswerable items)."""
    if not gold_answers:
        lowered = prediction.lower()
        abstained = any(phrase in lowered for phrase in abstain_phrases)
        val = 1.0 if abstained else 0.0
        return {"f1": val, "exact_match": val}

    return {
        "f1": max(compute_f1(prediction, gold) for gold in gold_answers),
        "exact_match": max(compute_exact_match(prediction, gold) for gold in gold_answers),
    }


def compute_recall_at_k(retrieved_ids: list[str], gold_chunk_id: str, k: int = 5) -> float:
    """Return 1.0 if gold_chunk_id appears in the top-k retrieved IDs."""
    if not gold_chunk_id:
        return 0.0
    return 1.0 if gold_chunk_id in retrieved_ids[:k] else 0.0


def evaluate_retrieval(
    qa_items: list[dict],
    search_fn: Callable[[str, int], list[str]],
    k: int = 5,
) -> dict[str, float]:
    """Compute Recall@k across all answerable items that specify gold_chunk_id."""
    hits: list[float] = []
    for item in qa_items:
        gold_id = (item.get("gold_chunk_id") or "").strip()
        if not gold_id or item.get("is_impossible"):
            continue
        retrieved = search_fn(item["question"], k)
        hits.append(compute_recall_at_k(retrieved, gold_id, k=k))

    recall = sum(hits) / len(hits) if hits else 0.0
    return {"num_evaluated": len(hits), f"recall_at_{k}": recall}


def validate_qa_file(qa_path: Path) -> dict[str, object]:
    """Verify SQuAD-compatible QA JSON structure and answer_start offsets."""
    items = json.loads(qa_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    answerable = 0
    unanswerable = 0

    for idx, item in enumerate(items):
        qid = item.get("id", f"index_{idx}")
        if not item.get("question"):
            errors.append(f"{qid}: missing question")
        answers = item.get("answers") or {}
        texts = answers.get("text") or []
        starts = answers.get("answer_start") or []

        if not texts:
            unanswerable += 1
            continue

        answerable += 1
        context = item.get("context", "")
        if len(texts) != len(starts):
            errors.append(f"{qid}: answers.text and answers.answer_start length mismatch")
            continue

        for ans_text, start in zip(texts, starts):
            pos = context.find(ans_text)
            if pos == -1:
                errors.append(f"{qid}: answer text not found verbatim in context: {ans_text!r}")
            elif pos != start:
                errors.append(
                    f"{qid}: answer_start={start} does not match context.find()={pos}"
                )

    return {
        "total_items": len(items),
        "answerable": answerable,
        "unanswerable": unanswerable,
        "errors": errors,
        "valid": len(errors) == 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate QA dataset or inspect metrics.")
    parser.add_argument("--validate-qa", type=Path, required=True)
    args = parser.parse_args()

    report = validate_qa_file(args.validate_qa)
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
