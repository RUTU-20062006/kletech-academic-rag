"""Full 4-configuration ablation & KPI benchmark runner (including SQuAD v1.1 reader eval)."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from src.evaluate import compute_recall_at_k, score_qa_prediction
from src.grounding import GroundingResult, LexicalGroundingChecker
from src.retrieve import RetrievedChunk


@dataclass
class ConfigMetrics:
    """Aggregated N1 KPI metrics for one pipeline configuration."""

    config_name: str
    num_questions: int
    answer_f1: float
    exact_match: float
    recall_at_5: float | None
    grounded_rate: float
    hallucination_rate: float
    avg_tokens_per_sec: float


def run_ablation_suite(
    qa_items: list[dict],
    configs: dict[
        str,
        tuple[
            Callable[[str, int], list[RetrievedChunk]] | None,
            Callable[[str, list[RetrievedChunk]], tuple[str, float]],
        ],
    ],
    grounding_checker=None,
    top_k: int = 5,
    out_dir: Path | None = Path("results"),
    squad_v1_f1: float | None = None,
) -> dict[str, object]:
    """Evaluate multiple RAG configurations on all 5 N1 KPIs and optionally save reports."""
    checker = grounding_checker or LexicalGroundingChecker()
    results: list[ConfigMetrics] = []

    for config_name, (retrieve_fn, generate_fn) in configs.items():
        f1_scores: list[float] = []
        em_scores: list[float] = []
        recall_hits: list[float] = []
        grounded_flags: list[float] = []
        hallucinated_flags: list[float] = []
        tps_values: list[float] = []

        for item in qa_items:
            question = item["question"]
            gold_answers = (item.get("answers") or {}).get("text") or []
            gold_chunk_id = (item.get("gold_chunk_id") or "").strip()

            retrieved: list[RetrievedChunk] = (
                retrieve_fn(question, top_k) if retrieve_fn is not None else []
            )
            if retrieve_fn is not None and gold_chunk_id and not item.get("is_impossible"):
                retrieved_ids = [r.chunk["chunk_id"] for r in retrieved]
                recall_hits.append(compute_recall_at_k(retrieved_ids, gold_chunk_id, k=top_k))

            answer, tps = generate_fn(question, retrieved)
            tps_values.append(tps)

            qa_score = score_qa_prediction(answer, gold_answers)
            f1_scores.append(qa_score["f1"])
            em_scores.append(qa_score["exact_match"])

            if retrieve_fn is not None:
                g_res: GroundingResult = checker.check(answer, retrieved)
                grounded_flags.append(1.0 if g_res.grounded else 0.0)
                hallucinated_flags.append(1.0 if g_res.hallucinated else 0.0)
            else:
                # No-RAG has no retrieved evidence to ground answers against unless it abstained
                abstained = score_qa_prediction(answer, [])["f1"] == 1.0
                grounded_flags.append(1.0 if abstained else 0.0)
                hallucinated_flags.append(0.0 if abstained else 1.0)

        n = len(qa_items) or 1
        metrics = ConfigMetrics(
            config_name=config_name,
            num_questions=len(qa_items),
            answer_f1=round((sum(f1_scores) / n) * 100, 2),
            exact_match=round((sum(em_scores) / n) * 100, 2),
            recall_at_5=(
                round((sum(recall_hits) / len(recall_hits)) * 100, 2) if recall_hits else None
            ),
            grounded_rate=round((sum(grounded_flags) / n) * 100, 2),
            hallucination_rate=round((sum(hallucinated_flags) / n) * 100, 2),
            avg_tokens_per_sec=round(sum(tps_values) / n, 2),
        )
        results.append(metrics)

    payload: dict[str, object] = {
        "kpis": {
            "target_answer_f1": 80.0,
            "target_recall_at_5": 90.0,
            "target_grounded_rate": 90.0,
            "target_hallucination_rate": 10.0,
            "target_tokens_per_sec": 20.0,
        },
        "squad_v1_reader_f1": squad_v1_f1,
        "configs": [asdict(m) for m in results],
    }

    if out_dir is not None:
        save_ablation_results(payload, out_dir)
    return payload


def save_ablation_results(payload: dict[str, object], out_dir: Path) -> None:
    """Persist ablation results to JSON and CSV for reports and the frontend dashboard."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "ablation_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = out_dir / "ablation_summary.csv"
    configs = payload.get("configs", [])
    if isinstance(configs, list) and configs:
        fieldnames = list(configs[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(configs)


def evaluate_squad_v1(
    generate_from_context_fn: Callable[[str, str], tuple[str, float]],
    max_samples: int = 50,
    split: str = "validation",
) -> dict[str, float]:
    """Benchmark reader F1 on rajpurkar/squad v1.1 (intended for Colab)."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("SQuAD evaluation requires the 'datasets' package.") from exc

    dataset = load_dataset("rajpurkar/squad", split=f"{split}[:{max_samples}]")
    f1_scores: list[float] = []
    em_scores: list[float] = []
    tps_list: list[float] = []

    for row in dataset:
        pred, tps = generate_from_context_fn(row["question"], row["context"])
        score = score_qa_prediction(pred, row["answers"]["text"])
        f1_scores.append(score["f1"])
        em_scores.append(score["exact_match"])
        tps_list.append(tps)

    n = len(f1_scores) or 1
    return {
        "samples": len(f1_scores),
        "squad_f1": round((sum(f1_scores) / n) * 100, 2),
        "squad_exact_match": round((sum(em_scores) / n) * 100, 2),
        "avg_tokens_per_sec": round(sum(tps_list) / n, 2),
    }
