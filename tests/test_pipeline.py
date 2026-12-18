"""Unit and integration tests for the N1 RAG pipeline, grounding, benchmark, and API."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.benchmark import run_ablation_suite
from src.evaluate import (
    compute_f1,
    compute_recall_at_k,
    evaluate_retrieval,
    score_qa_prediction,
    validate_qa_file,
)
from src.grounding import LexicalGroundingChecker
from src.ingest import ingest_directory, load_chunks
from src.qa_builder import draft_qa_heuristic, save_qa_dataset
from src.retrieve import (
    BM25Retriever,
    RetrievedChunk,
    apply_recency_boost,
    detect_out_of_scope,
    reciprocal_rank_fusion,
)


class TestN1RagPipeline(unittest.TestCase):
    def test_ingest_bm25_and_eval_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            raw_dir.mkdir()
            sample_doc = raw_dir / "sample_regulations_placeholder.txt"
            sample_doc.write_text(
                "Section 7.2 Attendance Requirement\n"
                "A student must maintain at least <MIN_ATTENDANCE>% attendance in each course "
                "to write the End Semester Examination (ESA).\n\n"
                "Section 8.1 Revaluation Rules\n"
                "Students may apply for answer script revaluation within seven working days.\n",
                encoding="utf-8",
            )

            chunks_path = tmp_path / "processed" / "chunks.jsonl"
            summary = ingest_directory(
                raw_dir=raw_dir, out_path=chunks_path, max_words=25, overlap_words=5
            )
            self.assertEqual(summary["files_processed"], 1)
            self.assertGreaterEqual(summary["total_chunks"], 2)

            chunks = load_chunks(chunks_path)
            retriever = BM25Retriever(chunks)
            results = retriever.search("attendance End Semester Examination", top_k=2)
            self.assertEqual(len(results), 2)
            self.assertEqual(results[0].chunk["section"], "7.2")

            gold_id = results[0].chunk["chunk_id"]
            qa_items = [
                {"id": "q1", "question": "attendance for ESA", "gold_chunk_id": gold_id},
                {
                    "id": "q2",
                    "question": "my personal CGPA",
                    "gold_chunk_id": "",
                    "is_impossible": True,
                },
            ]
            eval_res = evaluate_retrieval(
                qa_items,
                lambda q, k: [r.chunk["chunk_id"] for r in retriever.search(q, top_k=k)],
                k=5,
            )
            self.assertEqual(eval_res["num_evaluated"], 1)
            self.assertEqual(eval_res["recall_at_5"], 1.0)

    def test_reciprocal_rank_fusion_and_recency(self) -> None:
        c1 = {"chunk_id": "c1", "text": "old notice", "source_doc": "coe_old.pdf", "doc_date": "2024-01-01"}
        c2 = {"chunk_id": "c2", "text": "revised notice", "source_doc": "Revised_COE.pdf", "doc_date": "2026-08-01"}
        list_a = [RetrievedChunk(c1, 10.0, "bm25"), RetrievedChunk(c2, 5.0, "bm25")]
        list_b = [RetrievedChunk(c2, 0.9, "dense"), RetrievedChunk(c1, 0.7, "dense")]
        fused = reciprocal_rank_fusion([list_a, list_b], top_k=2)
        self.assertEqual(len(fused), 2)
        boosted = apply_recency_boost(fused)
        self.assertEqual(boosted[0].chunk["chunk_id"], "c2")

    def test_squad_metrics_and_qa_validation(self) -> None:
        self.assertGreater(compute_f1("at least 75%", "75%"), 0.4)
        self.assertEqual(compute_f1("75%", "75%"), 1.0)
        self.assertEqual(compute_recall_at_k(["a", "b", "c"], "b", k=5), 1.0)
        self.assertEqual(compute_recall_at_k(["a", "b", "c"], "z", k=5), 0.0)

        abstain_score = score_qa_prediction("I cannot answer this from the provided documents.", [])
        self.assertEqual(abstain_score["f1"], 1.0)

        sample_qa = Path("data/qa/sample_qa.json")
        report = validate_qa_file(sample_qa)
        self.assertTrue(report["valid"])
        self.assertEqual(report["total_items"], 2)

    def test_qa_validator_catches_bad_offset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_qa = Path(tmp) / "bad_qa.json"
            bad_qa.write_text(
                json.dumps(
                    [
                        {
                            "id": "bad1",
                            "context": "Hello world",
                            "question": "What?",
                            "answers": {"text": ["world"], "answer_start": [0]},
                        }
                    ]
                ),
                encoding="utf-8",
            )
            report = validate_qa_file(bad_qa)
            self.assertFalse(report["valid"])
            self.assertEqual(len(report["errors"]), 1)

    def test_ocr_fallback_recovers_scanned_pdf(self) -> None:
        import pymupdf

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            raw_dir.mkdir()
            pdf_path = raw_dir / "scanned_notice.pdf"
            doc = pymupdf.open()
            doc.new_page()
            doc.save(pdf_path)
            doc.close()

            chunks_path = tmp_path / "processed" / "chunks.jsonl"
            ocr_text = "Section 1.1 Revised Calendar of Events\nClasses commence on 01 September."
            with patch("src.ingest._ocr_pdf_page", return_value=ocr_text):
                summary = ingest_directory(raw_dir=raw_dir, out_path=chunks_path, use_ocr=True)

            self.assertEqual(summary["total_chunks"], 1)
            self.assertEqual(summary["ocr_recovered_pages_by_file"], {"scanned_notice.pdf": [1]})
            chunks = load_chunks(chunks_path)
            self.assertTrue(chunks[0]["ocr_used"])

    def test_grounding_checker_and_out_of_scope(self) -> None:
        self.assertIsNotNone(detect_out_of_scope("What is my current CGPA?"))
        self.assertIsNone(detect_out_of_scope("What is Registration Day?"))

        checker = LexicalGroundingChecker()
        ctx = [
            RetrievedChunk(
                chunk={"chunk_id": "c1", "text": "Course Title: Wireless and Mobile Networks. Credits: 4."},
                score=1.0,
                method="bm25",
            )
        ]
        ok = checker.check("Wireless and Mobile Networks has 4 credits.", ctx)
        self.assertTrue(ok.grounded)
        bad = checker.check("Wireless and Mobile Networks has 99 credits.", ctx)
        self.assertTrue(bad.hallucinated)

    def test_qa_builder_and_ablation_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            chunks = [
                {
                    "chunk_id": "doc1_chunk_0001",
                    "source_doc": "wmn.pdf",
                    "section": "1.1",
                    "doc_date": "2026-08-01",
                    "text": "Course Title: Wireless and Mobile Networks\nCredits: 4\nISA Marks: 50 ESA Marks: 50",
                }
            ]
            items = draft_qa_heuristic(chunks, max_items=10)
            qa_path = tmp_path / "draft_qa.json"
            val = save_qa_dataset(items, qa_path)
            self.assertTrue(val["valid"])
            self.assertGreaterEqual(val["total_items"], 4)

            bm25 = BM25Retriever(chunks)
            results_dir = tmp_path / "results"
            summary = run_ablation_suite(
                qa_items=items,
                configs={
                    "no_rag": (None, lambda q, r: ("unknown", 25.0)),
                    "bm25": (
                        lambda q, k: bm25.search(q, k),
                        lambda q, r: (
                            "I cannot answer this from the provided documents."
                            if "my " in q.lower()
                            else "Credits: 4 ISA Marks: 50 ESA Marks: 50",
                            30.0,
                        ),
                    ),
                },
                out_dir=results_dir,
            )
            self.assertEqual(len(summary["configs"]), 2)
            self.assertTrue((results_dir / "ablation_summary.json").exists())
            self.assertTrue((results_dir / "ablation_summary.csv").exists())

    def test_fastapi_endpoints_upload_chat_and_metrics(self) -> None:
        import io
        from fastapi import UploadFile
        from api.server import ChatRequest, create_app

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            raw_dir.mkdir()
            chunks_path = tmp_path / "processed" / "chunks.jsonl"
            results_dir = tmp_path / "results"
            app = create_app(
                raw_dir=raw_dir,
                chunks_path=chunks_path,
                inventory_path=tmp_path / "docs_inventory.csv",
                results_dir=results_dir,
                frontend_dir=Path("frontend"),
            )
            routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}

            index_resp = routes["/"]()
            self.assertEqual(index_resp.status_code, 200)
            self.assertEqual(routes["/api/health"]()["total_chunks"], 0)

            upload = UploadFile(
                file=io.BytesIO(b"Section 2.1 Attendance\nMinimum attendance is 85 percent."),
                filename="rules.txt",
            )
            up = routes["/api/upload"](files=[upload])
            self.assertEqual(up["ingestion"]["total_chunks"], 1)

            docs = routes["/api/documents"]()["documents"]
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0]["source_doc"], "rules.txt")

            chat_ok = routes["/api/chat"](ChatRequest(question="What is the minimum attendance?"))
            self.assertIn("85", chat_ok["answer"])
            self.assertTrue(chat_ok["grounding"]["grounded"])
            self.assertEqual(len(chat_ok["citations"]), 1)

            chat_oos = routes["/api/chat"](ChatRequest(question="What is my current CGPA?"))
            self.assertTrue(chat_oos["grounding"]["abstained"])

            chat_missing = routes["/api/chat"](ChatRequest(question="What is the attendance rule for backlog exams?"))
            self.assertTrue(chat_missing["grounding"]["abstained"])
            self.assertEqual(len(chat_missing["citations"]), 0)

            metrics = routes["/api/metrics"]()
            self.assertFalse(metrics["available"])


if __name__ == "__main__":
    unittest.main()
