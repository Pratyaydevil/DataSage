"""
rag.py
------
Retrieval over the business documentation in semantic/docs/.

WHAT THIS IS FOR
  The numbers come from SQL. This layer supplies the CONTEXT the numbers cannot:
  what a metric officially means, which caveats apply, and -- most importantly --
  whether a documented policy change lands in the same window as the movement we
  just measured. That last one is what turns "revenue fell" into "revenue fell,
  and here is the governance decision that plausibly explains it".

BE HONEST ABOUT THE SCALE
  This corpus is five documents and roughly 60 chunks. Calling that "RAG" and
  implying a vector-database engineering problem would be overselling it. What it
  genuinely is: a small, well-curated retrieval index where precision matters more
  than recall, and where the correct engineering choice is the SIMPLEST retriever
  that works. Say that in an interview rather than pretending you needed a GPU.

WHY TF-IDF IS THE DEFAULT
  1. It has no model download, so the container starts in seconds and fits inside
     a free-tier memory limit. That is a deployment requirement, not a shortcut.
  2. On a corpus this small, dense embeddings do not reliably beat lexical search,
     because the vocabulary is narrow and highly technical -- exact term matches
     on things like "AOV" or "West region" are precisely what we want to hit.
  3. It is deterministic, so the eval harness measures the LLM's behaviour rather
     than embedding drift.

  A sentence-transformer backend is available behind a flag for when the corpus
  grows or when paraphrased questions start missing. Switch when the eval says to,
  not before. `python -m datasage.rag --compare` prints both side by side.
"""

import glob
import os
import re
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import config


@dataclass
class Chunk:
    """One retrievable passage of business documentation."""

    doc: str            # source filename, shown to the user for provenance
    heading: str        # nearest markdown heading, used as a human-readable locator
    text: str
    chunk_id: int


@dataclass
class Retrieved:
    """A chunk plus the score that surfaced it."""

    chunk: Chunk
    score: float


def _split_into_chunks(text: str, doc_name: str, start_id: int) -> List[Chunk]:
    """
    Split a markdown document on its headings.

    Heading-based chunking, not fixed-size windows: these documents are already
    organised into semantically complete sections, and cutting at 500 characters
    would slice a metric definition in half. Respect the structure the author
    gave you instead of imposing an arbitrary one.
    """
    chunks: List[Chunk] = []
    current_heading = doc_name
    buffer: List[str] = []
    cid = start_id

    def flush():
        """Emit whatever is in the buffer as one chunk."""
        nonlocal cid, buffer
        body = "\n".join(buffer).strip()
        if len(body) > 40:           # drop near-empty fragments
            chunks.append(Chunk(doc=doc_name, heading=current_heading, text=body, chunk_id=cid))
            cid += 1
        buffer = []

    for line in text.splitlines():
        if re.match(r"^#{1,6}\s+", line):        # a markdown heading starts a new chunk
            flush()
            current_heading = re.sub(r"^#+\s*", "", line).strip()
            buffer = [line.strip()]              # keep the heading inside the chunk text
        else:
            buffer.append(line)
    flush()
    return chunks


class DocRetriever:
    """Small lexical retriever over the business documentation corpus."""

    def __init__(self, docs_dir: str = None, backend: str = "tfidf"):
        self.docs_dir = docs_dir or config.DOCS_DIR
        self.backend = backend
        self.chunks: List[Chunk] = []
        self._matrix = None
        self._vectorizer = None
        self._embedder = None
        self._load()

    def _load(self):
        """Read every markdown file, chunk it, and build the index."""
        paths = sorted(glob.glob(os.path.join(self.docs_dir, "*.md")))
        if not paths:
            raise FileNotFoundError(f"No .md documents found in {self.docs_dir}")

        cid = 0
        for p in paths:
            with open(p, "r", encoding="utf-8") as f:
                text = f.read()
            new = _split_into_chunks(text, os.path.basename(p), cid)
            self.chunks.extend(new)
            cid += len(new)

        corpus = [f"{c.heading}\n{c.text}" for c in self.chunks]

        if self.backend == "embedding":
            self._build_embedding_index(corpus)
        else:
            # sublinear_tf dampens repeated terms; a section that says "discount"
            # nine times should not outrank a section that defines it once.
            # ngram_range=(1,2) captures phrases like "average order value".
            self._vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=1,
            )
            self._matrix = self._vectorizer.fit_transform(corpus)

    def _build_embedding_index(self, corpus: List[str]):
        """Optional dense backend. Falls back to TF-IDF if the library is absent."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            print("sentence-transformers not installed; falling back to TF-IDF.")
            self.backend = "tfidf"
            self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            self._matrix = self._vectorizer.fit_transform(corpus)
            return
        self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self._matrix = self._embedder.encode(corpus, normalize_embeddings=True)

    def search(self, query: str, k: int = 4, min_score: float = 0.05) -> List[Retrieved]:
        """
        Return the top-k passages above a relevance floor.

        The floor matters more than k. Returning four weak passages for an
        unrelated question is how a model gets talked into citing an irrelevant
        policy as an explanation. Better to return nothing and say so.
        """
        if self.backend == "embedding" and self._embedder is not None:
            qv = self._embedder.encode([query], normalize_embeddings=True)
            sims = (self._matrix @ qv.T).ravel()
        else:
            qv = self._vectorizer.transform([query])
            sims = cosine_similarity(qv, self._matrix).ravel()

        order = np.argsort(sims)[::-1][:k]
        return [
            Retrieved(chunk=self.chunks[i], score=float(sims[i]))
            for i in order
            if sims[i] >= min_score
        ]

    def context_block(self, query: str, k: int = 4, max_chars: int = 3000) -> str:
        """
        Render retrieved passages as the block injected into the LLM prompt.

        Every passage is labelled with its source file and heading so the model
        can cite provenance, and so a reader can go and check it.
        """
        hits = self.search(query, k=k)
        if not hits:
            return "(No relevant business documentation found for this question.)"
        parts, total = [], 0
        for h in hits:
            block = f"[source: {h.chunk.doc} > {h.chunk.heading}]\n{h.chunk.text}"
            if total + len(block) > max_chars:
                break
            parts.append(block)
            total += len(block)
        return "\n\n---\n\n".join(parts)


_RETRIEVER: Optional[DocRetriever] = None


def get_retriever(backend: str = "tfidf") -> DocRetriever:
    """Module-level singleton so the index is built once, not on every Streamlit rerun."""
    global _RETRIEVER
    if _RETRIEVER is None or _RETRIEVER.backend != backend:
        _RETRIEVER = DocRetriever(backend=backend)
    return _RETRIEVER


if __name__ == "__main__":
    r = get_retriever()
    print(f"Indexed {len(r.chunks)} chunks from {r.docs_dir}\n")
    for q in [
        "why did West region SMB discounting increase",
        "how is net revenue defined",
        "can I sum active customers across quarters",
        "what is the capital of France",     # deliberate miss: should return nothing
    ]:
        print(f"Q: {q}")
        hits = r.search(q, k=2)
        if not hits:
            print("   (no relevant passage above threshold -- correct behaviour)\n")
            continue
        for h in hits:
            print(f"   {h.score:.3f}  {h.chunk.doc} > {h.chunk.heading}")
        print()
