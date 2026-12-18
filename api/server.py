"""FastAPI server exposing RAG chat, live PDF+OCR upload, documents, and KPI metrics."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.grounding import GroundingResult, LexicalGroundingChecker
from src.ingest import ingest_directory, load_chunks
from src.retrieve import (
    BM25Retriever,
    RetrievedChunk,
    apply_recency_boost,
    detect_out_of_scope,
)


ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)


class RuntimeState:
    """Holds active corpus, retrievers, and optional Colab GPU callbacks."""

    def __init__(
        self,
        raw_dir: Path,
        chunks_path: Path,
        inventory_path: Path,
        results_dir: Path,
        frontend_dir: Path,
    ) -> None:
        self.raw_dir = raw_dir
        self.chunks_path = chunks_path
        self.inventory_path = inventory_path
        self.results_dir = results_dir
        self.frontend_dir = frontend_dir

        self.mode = "local-extractive"
        self.chunks: list[dict] = []
        self.bm25: BM25Retriever | None = None
        self.grounding_checker = LexicalGroundingChecker()

        self.custom_retrieve_fn: Callable[[str, int], list[RetrievedChunk]] | None = None
        self.custom_generate_fn: Callable[[str, list[RetrievedChunk]], tuple[str, float]] | None = None
        self.on_reingest_fn: Callable[[list[dict]], None] | None = None

        self.reload_chunks()

    def reload_chunks(self) -> None:
        if self.chunks_path.exists():
            self.chunks = load_chunks(self.chunks_path)
        elif self.raw_dir.exists() and any(
            p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS for p in self.raw_dir.iterdir()
        ):
            ingest_directory(
                raw_dir=self.raw_dir,
                out_path=self.chunks_path,
                inventory_path=self.inventory_path,
            )
            self.chunks = load_chunks(self.chunks_path) if self.chunks_path.exists() else []
        else:
            self.chunks = []

        self.bm25 = BM25Retriever(self.chunks) if self.chunks else None
        if self.on_reingest_fn is not None:
            self.on_reingest_fn(self.chunks)


def _extractive_fallback_answer(question: str, retrieved: list[RetrievedChunk]) -> tuple[str, float]:
    """Zero-GPU local answerer that extracts the highest-overlap sentences with citations."""
    if not retrieved:
        return (
            "I cannot answer this from the provided documents. "
            "No matching passage was found in the current corpus.",
            0.0,
        )

    q_words = set(re.findall(r"[a-z0-9]+", question.lower())) - {
        "what", "when", "where", "which", "who", "how", "is", "are", "the", "a", "an", "in", "for", "of", "to", "does", "do"
    }
    t0 = time.perf_counter()
    best_sentences: list[tuple[float, str, dict]] = []

    for item in retrieved[:3]:
        for sent in SENTENCE_SPLIT_RE.split(item.chunk["text"]):
            sent_clean = sent.strip()
            if len(sent_clean) < 12:
                continue
            s_words = set(re.findall(r"[a-z0-9]+", sent_clean.lower()))
            overlap = len(q_words & s_words)
            if overlap > 0:
                best_sentences.append((overlap + max(item.score, 0.0) * 0.1, sent_clean, item.chunk))

    best_sentences.sort(key=lambda row: row[0], reverse=True)
    if not best_sentences:
        return (
            "I cannot answer this from the provided documents. "
            "No matching passage was found in the current corpus.",
            0.0,
        )

    chosen = best_sentences[:2]
    top_c = chosen[0][2]
    body = " ".join(row[1] for row in chosen)
    answer = f"{body} [Source: {top_c['source_doc']}, Section {top_c['section']}]"

    elapsed = max(time.perf_counter() - t0, 1e-4)
    approx_tokens = len(answer.split()) * 1.3
    return answer, round(approx_tokens / elapsed, 1)


def create_app(
    raw_dir: Path = Path("data/raw"),
    chunks_path: Path = Path("data/processed/chunks.jsonl"),
    inventory_path: Path = Path("data/docs_inventory.csv"),
    results_dir: Path = Path("results"),
    frontend_dir: Path = Path("frontend"),
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(title="KLE Tech Academic Assistant", version="1.0.0")
    state = RuntimeState(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        inventory_path=inventory_path,
        results_dir=results_dir,
        frontend_dir=frontend_dir,
    )
    app.state.rag = state

    if frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        html_path = state.frontend_dir / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(html_path)

    @app.get("/api/health")
    def health() -> dict[str, object]:
        docs = {c["source_doc"] for c in state.chunks}
        return {
            "status": "ok",
            "mode": state.mode,
            "total_chunks": len(state.chunks),
            "total_docs": len(docs),
        }

    @app.get("/api/documents")
    def list_documents() -> dict[str, object]:
        by_doc: dict[str, dict] = {}
        for c in state.chunks:
            name = c["source_doc"]
            if name not in by_doc:
                by_doc[name] = {
                    "source_doc": name,
                    "title": c.get("title", name),
                    "doc_type": c.get("doc_type", "unknown"),
                    "doc_date": c.get("doc_date", ""),
                    "academic_year": c.get("academic_year", ""),
                    "chunk_count": 0,
                    "ocr_chunks": 0,
                }
            by_doc[name]["chunk_count"] += 1
            if c.get("ocr_used"):
                by_doc[name]["ocr_chunks"] += 1
        return {"documents": sorted(by_doc.values(), key=lambda d: d["source_doc"])}

    @app.post("/api/upload")
    def upload_documents(files: list[UploadFile] = File(...)) -> dict[str, object]:
        state.raw_dir.mkdir(parents=True, exist_ok=True)
        saved_files: list[str] = []

        for upload in files:
            filename = Path(upload.filename or "").name
            if not filename or Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file '{filename}'. Upload .pdf, .txt, or .md files.",
                )
            dest = state.raw_dir / filename
            dest.write_bytes(upload.file.read())
            saved_files.append(filename)

        summary = ingest_directory(
            raw_dir=state.raw_dir,
            out_path=state.chunks_path,
            inventory_path=state.inventory_path,
            use_ocr=True,
        )
        state.reload_chunks()
        return {"uploaded": saved_files, "ingestion": summary}

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict[str, object]:
        t0 = time.perf_counter()
        query = req.question.strip()

        refusal = detect_out_of_scope(query)
        if refusal is not None:
            g_res = state.grounding_checker.check(refusal, [])
            return {
                "answer": refusal,
                "citations": [],
                "grounding": asdict(g_res),
                "tokens_per_sec": 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "mode": state.mode,
            }

        if not state.chunks or state.bm25 is None:
            raise HTTPException(
                status_code=400,
                detail="No documents indexed yet. Upload PDFs in the Documents tab first.",
            )

        if state.custom_retrieve_fn is not None:
            retrieved = state.custom_retrieve_fn(query, req.top_k)
        else:
            raw_hits = state.bm25.search(query, top_k=max(req.top_k, 10))
            retrieved = apply_recency_boost(raw_hits)[: req.top_k]

        if state.custom_generate_fn is not None:
            answer, tps = state.custom_generate_fn(query, retrieved)
        else:
            answer, tps = _extractive_fallback_answer(query, retrieved)

        g_res: GroundingResult = state.grounding_checker.check(answer, retrieved)
        citations = [
            {
                "rank": idx,
                "chunk_id": r.chunk["chunk_id"],
                "source_doc": r.chunk["source_doc"],
                "section": r.chunk.get("section", "general"),
                "page_start": r.chunk.get("page_start", 1),
                "page_end": r.chunk.get("page_end", 1),
                "doc_date": r.chunk.get("doc_date", ""),
                "ocr_used": bool(r.chunk.get("ocr_used", False)),
                "score": round(r.score, 3),
                "method": r.method,
                "text": r.chunk["text"],
            }
            for idx, r in enumerate(retrieved, start=1)
        ]

        return {
            "answer": answer,
            "citations": citations,
            "grounding": asdict(g_res),
            "tokens_per_sec": round(tps, 2),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "mode": state.mode,
        }

    @app.get("/api/metrics")
    def get_metrics() -> dict[str, object]:
        summary_path = state.results_dir / "ablation_summary.json"
        if summary_path.exists():
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            data["available"] = True
            return data
        return {
            "available": False,
            "kpis": {
                "target_answer_f1": 80.0,
                "target_recall_at_5": 90.0,
                "target_grounded_rate": 90.0,
                "target_hallucination_rate": 10.0,
                "target_tokens_per_sec": 20.0,
            },
            "squad_v1_reader_f1": None,
            "configs": [],
        }

    return app


app = create_app()
