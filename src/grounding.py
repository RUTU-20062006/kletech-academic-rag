"""Groundedness and hallucination verification (NLI cross-encoder + CPU lexical fallback)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.retrieve import RetrievedChunk


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "will",
    "with", "this", "these", "those", "can", "may", "should", "must", "based", "source",
    "section", "document", "according",
}

ABSTAIN_PHRASES = (
    "i cannot answer this from the provided documents",
    "cannot answer this from the provided",
    "not found in the documents",
    "not mentioned in the provided",
    "i don't know",
    "personal data",
)

WORD_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")


@dataclass
class GroundingResult:
    """Result of checking whether an answer is supported by retrieved context."""

    grounded: bool
    hallucinated: bool
    abstained: bool
    score: float
    label: str
    method: str


def is_abstention(answer: str) -> bool:
    """Return True if the model explicitly refused to guess."""
    lowered = answer.lower()
    return any(phrase in lowered for phrase in ABSTAIN_PHRASES)


class LexicalGroundingChecker:
    """Fast zero-GPU faithfulness checker comparing answer tokens/numbers to retrieved text."""

    def check(self, answer: str, retrieved: list[RetrievedChunk]) -> GroundingResult:
        if is_abstention(answer):
            return GroundingResult(
                grounded=True,
                hallucinated=False,
                abstained=True,
                score=1.0,
                label="Abstained Safely",
                method="lexical",
            )

        if not retrieved:
            return GroundingResult(
                grounded=False,
                hallucinated=True,
                abstained=False,
                score=0.0,
                label="No Context",
                method="lexical",
            )

        context_text = " ".join(r.chunk["text"] for r in retrieved).lower()
        context_tokens = set(WORD_RE.findall(context_text))

        # Ignore bracketed citation tags like [Source: file.pdf, Section 7.2]
        cleaned_answer = re.sub(r"\[source:[^\]]*\]", " ", answer, flags=re.IGNORECASE)
        answer_tokens = [
            tok for tok in WORD_RE.findall(cleaned_answer.lower()) if tok not in STOPWORDS
        ]
        if not answer_tokens:
            return GroundingResult(
                grounded=True,
                hallucinated=False,
                abstained=False,
                score=1.0,
                label="Grounded",
                method="lexical",
            )

        matched = sum(1 for tok in answer_tokens if tok in context_tokens)
        overlap_ratio = matched / len(answer_tokens)

        # Numeric facts (attendance %, marks, dates, course codes) must appear in context
        answer_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", cleaned_answer))
        context_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", context_text))
        unseen_numbers = answer_numbers - context_numbers

        grounded = overlap_ratio >= 0.55 and not unseen_numbers
        label = "Verified Grounded" if grounded else "Low Support"
        return GroundingResult(
            grounded=grounded,
            hallucinated=not grounded,
            abstained=False,
            score=round(overlap_ratio, 3),
            label=label,
            method="lexical",
        )


class NLIGroundingChecker:
    """NLI cross-encoder verifier (e.g. cross-encoder/nli-deberta-v3-small) for Colab/GPU."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        entailment_threshold: float = 0.45,
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError("NLIGroundingChecker requires sentence-transformers.") from exc
        self.model = CrossEncoder(model_name)
        self.entailment_threshold = entailment_threshold
        self.lexical_fallback = LexicalGroundingChecker()

    def check(self, answer: str, retrieved: list[RetrievedChunk]) -> GroundingResult:
        if is_abstention(answer):
            return GroundingResult(
                grounded=True,
                hallucinated=False,
                abstained=True,
                score=1.0,
                label="Abstained Safely",
                method="nli",
            )

        if not retrieved:
            return GroundingResult(
                grounded=False,
                hallucinated=True,
                abstained=False,
                score=0.0,
                label="No Context",
                method="nli",
            )

        context = "\n".join(r.chunk["text"] for r in retrieved[:5])
        cleaned_answer = re.sub(r"\[source:[^\]]*\]", "", answer, flags=re.IGNORECASE).strip()
        if not cleaned_answer:
            return self.lexical_fallback.check(answer, retrieved)

        # Standard NLI label order on nli-deberta-v3: [contradiction, entailment, neutral]
        logits = self.model.predict([(context, cleaned_answer)], apply_softmax=True)[0]
        entail_prob = float(logits[1]) if len(logits) >= 2 else float(logits[0])
        contradict_prob = float(logits[0]) if len(logits) >= 3 else 0.0

        grounded = entail_prob >= self.entailment_threshold and contradict_prob < 0.5
        label = "Verified Grounded" if grounded else "Low Support"
        return GroundingResult(
            grounded=grounded,
            hallucinated=not grounded,
            abstained=False,
            score=round(entail_prob, 3),
            label=label,
            method="nli",
        )
