"""Retrieval modules: BM25 keyword search, Dense FAISS, Hybrid (RRF), and Reranker."""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.ingest import load_chunks


TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer that preserves clause numbers like 7.2 and course codes."""
    return TOKEN_RE.findall(text.lower())


@dataclass
class RetrievedChunk:
    """Search result wrapping a chunk dict and its relevance score."""

    chunk: dict
    score: float
    method: str


class BM25Retriever:
    """BM25 keyword retriever using rank-bm25 when installed, or a pure-Python fallback."""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.tokenized_corpus = [tokenize(c["text"]) for c in chunks]
        self.k1 = k1
        self.b = b
        self._bm25 = None

        try:
            from rank_bm25 import BM25Okapi

            if self.tokenized_corpus:
                self._bm25 = BM25Okapi(self.tokenized_corpus, k1=k1, b=b)
        except ImportError:
            self._init_fallback()

    def _init_fallback(self) -> None:
        """Compute basic IDF stats so BM25 works even before installing rank-bm25."""
        n_docs = len(self.tokenized_corpus)
        self._doc_freqs: Counter[str] = Counter()
        self._doc_lens = [len(doc) for doc in self.tokenized_corpus]
        self._avgdl = sum(self._doc_lens) / n_docs if n_docs else 0.0
        for doc in self.tokenized_corpus:
            for term in set(doc):
                self._doc_freqs[term] += 1
        self._idf = {
            term: math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in self._doc_freqs.items()
        }

    def _score_fallback(self, query_tokens: list[str]) -> list[float]:
        scores: list[float] = []
        avgdl = self._avgdl or 1.0
        for doc, doc_len in zip(self.tokenized_corpus, self._doc_lens):
            tf_counts = Counter(doc)
            score = 0.0
            for term in query_tokens:
                if term not in tf_counts:
                    continue
                tf = tf_counts[term]
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            scores.append(score)
        return scores

    def search(
        self, query: str, top_k: int = 5, min_score: float | None = None
    ) -> list[RetrievedChunk]:
        """Return top_k chunks matching query by BM25 score."""
        if not self.chunks:
            return []
        query_tokens = tokenize(query)
        if self._bm25 is not None:
            scores = self._bm25.get_scores(query_tokens)
        else:
            scores = self._score_fallback(query_tokens)

        ranked_indices = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
        results: list[RetrievedChunk] = []
        for i in ranked_indices[:top_k]:
            sc = float(scores[i])
            if min_score is not None and sc <= min_score:
                continue
            results.append(RetrievedChunk(chunk=self.chunks[i], score=sc, method="bm25"))
        return results


class DenseRetriever:
    """Dense vector retriever using sentence-transformers + FAISS cosine similarity."""

    def __init__(
        self,
        chunks: list[dict],
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
        index=None,
    ) -> None:
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Dense retrieval requires sentence-transformers and faiss-cpu. "
                "Run on Colab or install requirements-colab.txt."
            ) from exc

        self.chunks = chunks
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        if index is not None:
            self.index = index
            return

        texts = [c["text"] for c in chunks]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype("float32"))

    def save(self, index_path: Path) -> None:
        """Persist FAISS index to disk so Colab/API restarts skip re-embedding."""
        import faiss

        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))

    @classmethod
    def load(
        cls,
        chunks: list[dict],
        index_path: Path,
        model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> "DenseRetriever":
        """Load a persisted FAISS index from disk if chunk count matches."""
        import faiss

        index = faiss.read_index(str(index_path))
        if index.ntotal != len(chunks):
            raise ValueError(
                f"FAISS index count ({index.ntotal}) does not match chunks ({len(chunks)})."
            )
        return cls(chunks=chunks, model_name=model_name, index=index)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Return top_k chunks by cosine similarity."""
        if not self.chunks:
            return []
        q_emb = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q_emb.astype("float32"), k)
        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append(
                    RetrievedChunk(chunk=self.chunks[int(idx)], score=float(score), method="dense")
                )
        return results


def reciprocal_rank_fusion(
    result_lists: list[list[RetrievedChunk]],
    top_k: int = 20,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Merge multiple ranked lists via Reciprocal Rank Fusion (RRF)."""
    fused_scores: dict[str, float] = {}
    chunk_by_id: dict[str, dict] = {}

    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            cid = item.chunk["chunk_id"]
            chunk_by_id[cid] = item.chunk
            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    sorted_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)
    return [
        RetrievedChunk(chunk=chunk_by_id[cid], score=fused_scores[cid], method="hybrid_rrf")
        for cid in sorted_ids[:top_k]
    ]


class CrossEncoderReranker:
    """Cross-encoder reranker (e.g., BAAI/bge-reranker-base) for top-N candidates."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "CrossEncoderReranker requires sentence-transformers."
            ) from exc
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Score (query, candidate_text) pairs jointly and return top_k."""
        if not candidates:
            return []
        pairs = [(query, c.chunk["text"]) for c in candidates]
        scores = self.model.predict(pairs)
        rescored = [
            RetrievedChunk(chunk=c.chunk, score=float(score), method="reranked")
            for c, score in zip(candidates, scores)
        ]
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored[:top_k]


PERSONAL_QUERY_RE = re.compile(
    r"\b(?:my\s+(?:[a-z0-9]+\s+){0,2}"
    r"(?:cgpa|sgpa|gpa|marks|grades?|score|usn|roll\s*number|attendance|backlog|result|fees?|timetable)"
    r"|today'?s\s+timetable)\b",
    re.IGNORECASE,
)


def detect_out_of_scope(query: str) -> str | None:
    """Catch personal student-record or live-schedule queries before retrieval."""
    if PERSONAL_QUERY_RE.search(query):
        return (
            "I cannot answer this from the provided documents because personal student records "
            "(such as your CGPA, marks, USN, or live timetable) are not included in the university rules and syllabus corpus."
        )
    return None


def apply_recency_boost(
    results: list[RetrievedChunk],
    revision_bonus: float = 0.03,
    year_bonus: float = 0.01,
) -> list[RetrievedChunk]:
    """Slightly boost revised circulars and newer document years when scores are close."""
    if not results:
        return []
    boosted: list[RetrievedChunk] = []
    for item in results:
        c = item.chunk
        bonus = 0.0
        title_or_name = f"{c.get('title', '')} {c.get('source_doc', '')}".lower()
        if "revised" in title_or_name:
            bonus += revision_bonus
        date_str = str(c.get("doc_date") or "")
        year_match = re.match(r"^(20\d{2})", date_str)
        if year_match:
            year = int(year_match.group(1))
            bonus += max(0, year - 2022) * year_bonus
        boosted.append(
            RetrievedChunk(chunk=c, score=item.score + bonus, method=item.method)
        )
    boosted.sort(key=lambda item: item.score, reverse=True)
    return boosted


def main() -> None:
    parser = argparse.ArgumentParser(description="Test local BM25 retrieval on chunks.")
    parser.add_argument("--chunks", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    retriever = BM25Retriever(chunks)
    results = retriever.search(args.query, top_k=args.top_k)
    for rank, res in enumerate(results, start=1):
        c = res.chunk
        preview = c["text"][:160].replace("\n", " ")
        print(
            f"[{rank}] score={res.score:.3f} | {c['chunk_id']} | "
            f"{c['source_doc']} (sec {c['section']})\n    {preview}..."
        )


if __name__ == "__main__":
    main()
