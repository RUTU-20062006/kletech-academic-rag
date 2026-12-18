"""Document ingestion, scan detection, and clause-aware chunking for N1 RAG."""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


SECTION_HEADER_RE = re.compile(
    r"^(?:"
    r"(?:section|regulation|clause|rule|article|unit|module)\s+[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*"
    r"|\d+(?:\.\d+)+\s+[A-Z]"
    r"|(?:course\s+code|course\s+title)\s*:"
    r")",
    re.IGNORECASE,
)

PAGE_NUMBER_ONLY_RE = re.compile(r"^\s*(?:page\s*)?\d+(?:\s*/\s*\d+)?\s*$", re.IGNORECASE)


@dataclass
class Chunk:
    """Single searchable text chunk with source metadata."""

    chunk_id: str
    doc_id: str
    source_doc: str
    title: str
    doc_type: str
    doc_date: str
    academic_year: str
    section: str
    page_start: int
    page_end: int
    word_count: int
    text: str
    ocr_used: bool = False


def clean_page_text(raw_text: str) -> str:
    """Normalize whitespace and strip standalone page-number lines."""
    lines: list[str] = []
    for line in raw_text.splitlines():
        stripped = " ".join(line.split())
        if not stripped or PAGE_NUMBER_ONLY_RE.match(stripped):
            continue
        lines.append(stripped)
    return "\n".join(lines)


def load_inventory(inventory_path: Path | None) -> dict[str, dict[str, str]]:
    """Load docs_inventory.csv keyed by file_name, ignoring comment rows."""
    if not inventory_path or not inventory_path.exists():
        return {}
    inventory: dict[str, dict[str, str]] = {}
    with inventory_path.open("r", encoding="utf-8", newline="") as handle:
        filtered = (line for line in handle if not line.lstrip().startswith("#"))
        reader = csv.DictReader(filtered)
        for row in reader:
            file_name = (row.get("file_name") or "").strip()
            if file_name:
                inventory[file_name] = {k: (v or "").strip() for k, v in row.items()}
    return inventory


_OCR_ENGINE = None


def _get_ocr_engine():
    """Lazy-load RapidOCR once when a scanned PDF page is encountered."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            return None
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _ocr_pdf_page(page, dpi: int = 200) -> str:
    """Render a PyMuPDF page to PNG bytes and run RapidOCR."""
    ocr = _get_ocr_engine()
    if ocr is None:
        return ""
    pix = page.get_pixmap(dpi=dpi)
    result, _ = ocr(pix.tobytes("png"))
    if not result:
        return ""
    return "\n".join(str(line[1]) for line in result if len(line) > 1 and line[1])


def extract_pages(
    file_path: Path, use_ocr: bool = True
) -> tuple[list[tuple[int, str]], list[int], list[int]]:
    """Extract (page_number, cleaned_text) pairs, scanned pages, and OCR-recovered pages."""
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md"}:
        text = clean_page_text(file_path.read_text(encoding="utf-8"))
        return ([(1, text)] if text else []), [], []

    if suffix != ".pdf":
        raise ValueError(f"Unsupported file type: {file_path.name}")

    try:
        import pymupdf
    except ImportError as exc:
        raise ImportError(
            "PyMuPDF is required to read PDFs. Install it with: pip install pymupdf"
        ) from exc

    pages: list[tuple[int, str]] = []
    scanned_pages: list[int] = []
    ocr_pages: list[int] = []
    with pymupdf.open(file_path) as doc:
        for idx, page in enumerate(doc, start=1):
            cleaned = clean_page_text(page.get_text("text"))
            if len(cleaned) < 30:
                scanned_pages.append(idx)
                if use_ocr:
                    ocr_cleaned = clean_page_text(_ocr_pdf_page(page))
                    if len(ocr_cleaned) > len(cleaned):
                        cleaned = ocr_cleaned
                        ocr_pages.append(idx)
            if cleaned:
                pages.append((idx, cleaned))
    return pages, scanned_pages, ocr_pages


def _split_into_clause_blocks(pages: list[tuple[int, str]]) -> list[tuple[str, int, int, str]]:
    """Group lines into logical clause/section blocks tracking page spans."""
    blocks: list[tuple[str, int, int, list[str]]] = []
    current_section = "general"
    current_lines: list[str] = []
    start_page = pages[0][0] if pages else 1
    end_page = start_page

    for page_num, text in pages:
        for line in text.splitlines():
            if SECTION_HEADER_RE.match(line):
                if current_lines:
                    blocks.append((current_section, start_page, end_page, current_lines))
                current_section = _extract_section_label(line)
                current_lines = [line]
                start_page = page_num
                end_page = page_num
            else:
                if not current_lines:
                    start_page = page_num
                current_lines.append(line)
                end_page = page_num

    if current_lines:
        blocks.append((current_section, start_page, end_page, current_lines))

    return [(sec, p1, p2, "\n".join(lines)) for sec, p1, p2, lines in blocks]


def _extract_section_label(header_line: str) -> str:
    """Extract a concise section/clause identifier from a header line."""
    numbered = re.search(r"\b\d+(?:\.\d+)*\b", header_line)
    if numbered:
        return numbered.group(0)
    code = re.search(r"\b(?=[A-Za-z0-9-]*\d)[A-Za-z0-9-]{2,15}\b", header_line)
    if code:
        return code.group(0)
    return header_line[:40].strip()


def _split_long_block(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Split oversized blocks using a word sliding window while keeping overlap."""
    words = text.split()
    if len(words) <= max_words:
        return [text]

    step = max(1, max_words - overlap_words)
    parts: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + max_words]
        parts.append(" ".join(window))
        if start + max_words >= len(words):
            break
    return parts


def chunk_document(
    file_path: Path,
    meta: dict[str, str] | None = None,
    max_words: int = 300,
    overlap_words: int = 50,
    use_ocr: bool = True,
) -> tuple[list[Chunk], list[int], list[int]]:
    """Extract and chunk one document into Chunk objects."""
    pages, scanned_pages, ocr_pages = extract_pages(file_path, use_ocr=use_ocr)
    if not pages:
        return [], scanned_pages, ocr_pages

    meta = meta or {}
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", file_path.stem).strip("_")
    doc_id = meta.get("doc_id") or stem
    title = meta.get("title") or file_path.stem.replace("_", " ")
    doc_type = meta.get("doc_type") or "unknown"
    doc_date = meta.get("issue_date") or ""
    academic_year = meta.get("academic_year") or ""

    blocks = _split_into_clause_blocks(pages)
    chunks: list[Chunk] = []
    counter = 1

    # Merge tiny consecutive blocks if they belong to the same page/flow and stay under max_words
    buffered_text = ""
    buffered_section = "general"
    buf_p1 = pages[0][0]
    buf_p2 = pages[0][0]

    ocr_page_set = set(ocr_pages)

    def flush_buffer() -> None:
        nonlocal counter, buffered_text
        if not buffered_text.strip():
            return
        used_ocr = any(p in ocr_page_set for p in range(buf_p1, buf_p2 + 1))
        for part in _split_long_block(buffered_text.strip(), max_words, overlap_words):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}_chunk_{counter:04d}",
                    doc_id=doc_id,
                    source_doc=file_path.name,
                    title=title,
                    doc_type=doc_type,
                    doc_date=doc_date,
                    academic_year=academic_year,
                    section=buffered_section,
                    page_start=buf_p1,
                    page_end=buf_p2,
                    word_count=len(part.split()),
                    text=part,
                    ocr_used=used_ocr,
                )
            )
            counter += 1
        buffered_text = ""

    for section, p1, p2, block_text in blocks:
        candidate = f"{buffered_text}\n{block_text}".strip() if buffered_text else block_text
        if buffered_text and len(candidate.split()) > max_words:
            flush_buffer()
            buffered_text = block_text
            buffered_section = section
            buf_p1, buf_p2 = p1, p2
        else:
            if not buffered_text:
                buffered_section = section
                buf_p1 = p1
            buf_p2 = p2
            buffered_text = candidate

    flush_buffer()
    return chunks, scanned_pages, ocr_pages


def ingest_directory(
    raw_dir: Path,
    out_path: Path,
    inventory_path: Path | None = None,
    max_words: int = 300,
    overlap_words: int = 50,
    use_ocr: bool = True,
) -> dict[str, object]:
    """Ingest all PDF/TXT/MD files in raw_dir and write chunks JSONL."""
    inventory = load_inventory(inventory_path)
    files = sorted(
        p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"}
    )
    all_chunks: list[Chunk] = []
    scanned_report: dict[str, list[int]] = {}
    ocr_report: dict[str, list[int]] = {}
    unrecovered_report: dict[str, list[int]] = {}

    for file_path in files:
        chunks, scanned_pages, ocr_pages = chunk_document(
            file_path=file_path,
            meta=inventory.get(file_path.name),
            max_words=max_words,
            overlap_words=overlap_words,
            use_ocr=use_ocr,
        )
        all_chunks.extend(chunks)
        if scanned_pages:
            scanned_report[file_path.name] = scanned_pages
        if ocr_pages:
            ocr_report[file_path.name] = ocr_pages
        missing = [p for p in scanned_pages if p not in set(ocr_pages)]
        if missing:
            unrecovered_report[file_path.name] = missing

    save_chunks(all_chunks, out_path)
    return {
        "files_processed": len(files),
        "total_chunks": len(all_chunks),
        "scanned_pages_by_file": scanned_report,
        "ocr_recovered_pages_by_file": ocr_report,
        "unrecovered_scanned_pages_by_file": unrecovered_report,
        "output_path": str(out_path),
    }


def save_chunks(chunks: Iterable[Chunk], out_path: Path) -> None:
    """Write chunks to a JSONL file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_chunks(chunks_path: Path) -> list[dict]:
    """Load chunks from a JSONL file."""
    chunks: list[dict] = []
    with chunks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDFs/text into RAG chunks.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--inventory", type=Path, default=Path("data/docs_inventory.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--max-words", type=int, default=300)
    parser.add_argument("--overlap-words", type=int, default=50)
    parser.add_argument("--no-ocr", action="store_true", help="Disable OCR fallback on scanned pages")
    args = parser.parse_args()

    summary = ingest_directory(
        raw_dir=args.raw_dir,
        out_path=args.out,
        inventory_path=args.inventory,
        max_words=args.max_words,
        overlap_words=args.overlap_words,
        use_ocr=not args.no_ocr,
    )
    print(json.dumps(summary, indent=2))
    if summary["unrecovered_scanned_pages_by_file"]:
        print(
            "\n[WARNING] Some scanned pages could not be recovered via OCR. "
            "Make sure rapidocr-onnxruntime is installed."
        )


if __name__ == "__main__":
    main()
