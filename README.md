# N1: KLE Tech Academic Assistant (Domain RAG + LLM)

A beginner-friendly, end-to-end **Retrieval-Augmented Generation (RAG)** project for answering questions about **KLE Tech academic rules, curriculum, syllabi, and circulars** strictly from official documents—with citations and low hallucination.

---

## Where & How We Build This

Because your local PC has **Python 3.13** and **Git** (without an NVIDIA GPU), we split the work cleanly:

| Task | Where it runs | Why |
|---|---|---|
| Document collection, PDF cleaning, chunking, QA dataset creation, BM25 retrieval, metric scripts | **Your Local PC** (`DL_RAG` folder) | Fast, easy to edit files, no GPU needed |
| Dense embeddings, FAISS, Cross-Encoder Reranker, 3B–7B LLM generation, LoRA fine-tuning, Gradio Demo | **Google Colab (Free T4 GPU)** | Gives you 16 GB VRAM to hit the **≥ 20 tokens/s** KPI |

The exact same Python code in `src/` works in both places.

---

## Project Folder Structure

```text
DL_RAG/
├── data/
│   ├── raw/                  # Put your real KLE Tech PDFs here (never edited)
│   ├── processed/            # Auto-generated cleaned chunks (chunks.jsonl)
│   ├── qa/                   # Your 200-300 domain QA pairs (SQuAD format)
│   └── docs_inventory.csv    # Tracking sheet: file names, dates, scanned status
├── notebooks/
│   └── 01_colab_rag_pipeline.ipynb  # Run GPU experiments, KPIs & Gradio demo on Colab
├── src/
│   ├── ingest.py             # Extract PDF text, detect scans, chunk by clause/section
│   ├── retrieve.py           # BM25 keyword search, Dense FAISS search, Hybrid + Reranker
│   └── evaluate.py           # Answer F1, Recall@5, Grounded rate, Hallucination, Tokens/s
├── results/                  # Saved evaluation tables & ablation outputs
├── tests/
│   └── test_pipeline.py      # Automated sanity tests
├── requirements-local.txt    # Lightweight CPU packages for your laptop
├── requirements-colab.txt    # Full GPU packages for Google Colab
└── README.md
```

---

## Target KPIs (N1 Worklet)

1. **Answer F1** ≥ 80%
2. **Recall@5** ≥ 90%
3. **Grounded-answer rate** ≥ 90%
4. **Hallucination rate** ≤ 10%
5. **Generation speed** ≥ 20 tokens/s

---

## Step-by-Step Guide (From Zero)

### Step 1: Set up your local Python environment (once)
Open a terminal in `DL_RAG`:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-local.txt
```

Run the built-in sanity tests to verify everything works:
```powershell
pytest
```

### Step 2: Collect 10–20 Official KLE Tech Documents
Download official PDFs (newest versions first) from `kletech.ac.in`, your student portal/ERP, or your department office/HoD:
- Academic regulations (attendance, ISA/ESA, grading, backlog, promotion)
- Branch curriculum & syllabus booklet
- Exam/revaluation/project/lab circulars

Save them in `data/raw/` and log every file in `data/docs_inventory.csv`.

### Step 3: Extract & Chunk PDFs Locally
Run ingestion to turn your PDFs into structured chunks (`data/processed/chunks.jsonl`) and flag any scanned pages that need OCR:
```powershell
python -m src.ingest --raw-dir data/raw --inventory data/docs_inventory.csv --out data/processed/chunks.jsonl
```

### Step 4: Test Search Locally (BM25)
Check that keyword search finds the right chunks before touching any GPU:
```powershell
python -m src.retrieve --chunks data/processed/chunks.jsonl --query "minimum attendance for ESA" --top-k 5
```

### Step 5: Draft & Validate Your Domain QA Set (200–300 Questions)
Auto-draft candidate QA pairs from your chunks, review/correct them, and save as `data/qa/domain_qa.json`:
```powershell
python -m src.qa_builder --chunks data/processed/chunks.jsonl --out data/qa/draft_domain_qa.json
python -m src.evaluate --validate-qa data/qa/draft_domain_qa.json
```

### Step 5b: Launch the Web Frontend Locally (Extractive Mode)
Start the FastAPI server and open `http://127.0.0.1:8000` in your browser to test the Chat UI, Citations Drawer, Live PDF+OCR Upload, and KPI Dashboard locally:
```powershell
.\.venv\Scripts\uvicorn.exe api.server:app --reload
```

### Step 6: Run Full GPU RAG, 4-Config Ablation & Web UI on Google Colab
1. Upload the updated `DL_RAG` files (or push to GitHub and clone) in Google Drive.
2. Open `notebooks/01_colab_rag_pipeline.ipynb` in **Google Colab** (**Runtime → Change runtime type → T4 GPU**).
3. Run all cells to:
   - Build & cache the FAISS dense index (`data/processed/faiss.index`)
   - Run the **4-Config Ablation** (`No-RAG`, `BM25`, `Dense FAISS`, `Hybrid + Reranker + Recency`) + **NLI Groundedness** + **SQuAD v1.1** benchmark
   - Save `results/ablation_summary.json` and launch the **FastAPI Web Frontend** directly from Colab!
