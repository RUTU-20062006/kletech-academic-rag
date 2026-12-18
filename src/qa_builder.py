"""Helper to draft SQuAD-compatible domain QA pairs from chunks for human verification."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Callable

from src.evaluate import validate_qa_file
from src.ingest import load_chunks


DEFAULT_OUT_OF_SCOPE = [
    "What is my current CGPA?",
    "What is my attendance percentage right now?",
    "What is today's class timetable for my section?",
]

FACT_PATTERNS = [
    (
        re.compile(r"(Course\s+Title\s*:\s*[^\n]+)", re.IGNORECASE),
        "What is the course title mentioned in {source_doc} ({section})?",
        "syllabus_lookup",
    ),
    (
        re.compile(r"(Credits\s*:\s*\d+)", re.IGNORECASE),
        "How many credits are listed in {source_doc} ({section})?",
        "syllabus_lookup",
    ),
    (
        re.compile(r"(ISA\s+Marks\s*:\s*\d+[^,\n]*ESA\s+Marks\s*:\s*\d+)", re.IGNORECASE),
        "What is the ISA and ESA marks split in {source_doc} ({section})?",
        "rule_lookup",
    ),
    (
        re.compile(r"(Platform\s*:\s*[^\n]+)", re.IGNORECASE),
        "Which hardware platform is used in {source_doc}?",
        "lab_lookup",
    ),
    (
        re.compile(r"(Registration\s+Day\s*:\s*[^\n]+)", re.IGNORECASE),
        "When is Registration Day according to {source_doc}?",
        "calendar_lookup",
    ),
]


def _extract_json_object(raw_text: str) -> dict | None:
    """Parse first JSON object found in an LLM response."""
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def draft_qa_with_llm(
    chunks: list[dict],
    llm_generate_fn: Callable[[str], str],
    max_items: int = 100,
) -> list[dict]:
    """Use an LLM callback to propose extractive SQuAD-style QAs from chunks."""
    items: list[dict] = []
    idx = 1

    for chunk in chunks:
        if len(items) >= max_items:
            break
        context = chunk["text"]
        if len(context.split()) < 25:
            continue

        prompt = (
            "Create ONE factual question from the passage below, and copy the SHORT exact answer "
            "verbatim from the passage (under 12 words). Reply ONLY as JSON with keys "
            '"question", "answer", "question_type".\n\n'
            f"Passage:\n{context}"
        )
        parsed = _extract_json_object(llm_generate_fn(prompt))
        if not parsed:
            continue

        question = str(parsed.get("question", "")).strip()
        answer = str(parsed.get("answer", "")).strip()
        if not question or not answer:
            continue

        pos = context.find(answer)
        if pos == -1:
            continue

        items.append(
            {
                "id": f"draft_qa_{idx:04d}",
                "context": context,
                "question": question,
                "answers": {"text": [answer], "answer_start": [pos]},
                "source_doc": chunk["source_doc"],
                "section": chunk.get("section", "general"),
                "question_type": str(parsed.get("question_type", "general")),
                "gold_chunk_id": chunk["chunk_id"],
                "doc_date": chunk.get("doc_date", ""),
                "verified": False,
            }
        )
        idx += 1

    return items


def draft_qa_heuristic(chunks: list[dict], max_items: int = 60) -> list[dict]:
    """Zero-GPU pattern-based QA drafter for quick local starter sets."""
    items: list[dict] = []
    idx = 1

    for chunk in chunks:
        context = chunk["text"]
        for pattern, q_template, q_type in FACT_PATTERNS:
            if len(items) >= max_items:
                break
            match = pattern.search(context)
            if not match:
                continue
            ans = match.group(1).strip()
            pos = context.find(ans)
            if pos == -1:
                continue
            question = q_template.format(
                source_doc=chunk["source_doc"], section=chunk.get("section", "general")
            )
            items.append(
                {
                    "id": f"draft_qa_{idx:04d}",
                    "context": context,
                    "question": question,
                    "answers": {"text": [ans], "answer_start": [pos]},
                    "source_doc": chunk["source_doc"],
                    "section": chunk.get("section", "general"),
                    "question_type": q_type,
                    "gold_chunk_id": chunk["chunk_id"],
                    "doc_date": chunk.get("doc_date", ""),
                    "verified": False,
                }
            )
            idx += 1

    for oos_idx, q in enumerate(DEFAULT_OUT_OF_SCOPE, start=1):
        items.append(
            {
                "id": f"draft_oos_{oos_idx:04d}",
                "context": chunks[0]["text"] if chunks else "",
                "question": q,
                "answers": {"text": [], "answer_start": []},
                "is_impossible": True,
                "source_doc": "none",
                "section": "none",
                "question_type": "out_of_scope",
                "gold_chunk_id": "",
                "doc_date": "",
                "verified": False,
            }
        )
    return items


def save_qa_dataset(items: list[dict], out_path: Path) -> dict[str, object]:
    """Save QA items to JSON and validate offsets automatically."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    return validate_qa_file(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draft SQuAD-compatible QA items from chunks.")
    parser.add_argument("--chunks", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/qa/draft_domain_qa.json"))
    parser.add_argument("--max-items", type=int, default=60)
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    items = draft_qa_heuristic(chunks, max_items=args.max_items)
    report = save_qa_dataset(items, args.out)
    print(f"Drafted {len(items)} QA items -> {args.out}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
