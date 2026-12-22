"""
Step 4a: Retrieval: find the chunks that best match a question.

This is the "R" in RAG. Everything before this step was preparation
(chunk -> embed -> store). Now, for every user question:

    1. embed the QUESTION       (1 small API call, the chunks are already embedded)
    2. score it against EVERY stored chunk vector   ->  matrix @ q
    3. return the top_k highest-scoring chunks

Why `matrix @ q` works:
  - `matrix` has one row per chunk (21 x 768), `q` is the question (768).
  - All vectors are normalised to length 1, so a dot product IS the cosine
    similarity. Multiplying the matrix by q does all 21 dot products at once
    and gives 21 scores.

The Retriever loads campus.db ONCE when created, so asking many questions
(e.g. in the Streamlit app) doesn't re-read the database every time.

Try it from the repo root (needs campus.db: run `python -m rag.build_index` first):
    python -m rag.retriever
    python -m rag.retriever "Where can I swim?"
"""

from dataclasses import dataclass

import numpy as np

from rag.chunker import Chunk
from rag.embedder import embed_query
from rag.vector_store import DEFAULT_DB_PATH, VectorStore


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity: higher = more relevant


class Retriever:
    def __init__(self, db_path=DEFAULT_DB_PATH, embed_query_fn=embed_query):
        """
        Load every chunk and vector from the database into memory.
        `embed_query_fn` is swappable so tests can use a fake instead of Gemini.
        """
        with VectorStore(db_path) as store:
            self.chunks, self.matrix = store.load()
        if not self.chunks:
            raise RuntimeError(f"No chunks in {db_path}. Run `python -m rag.build_index` first.")
        self.embed_query_fn = embed_query_fn

    def search(self, question: str, top_k: int = 3) -> list[SearchResult]:
        """Return the top_k chunks most similar to the question, best first."""
        q = self.embed_query_fn(question)          # 1. question -> vector
        scores = self.matrix @ q                   # 2. one score per chunk
        best = np.argsort(scores)[::-1][:top_k]    # 3. indexes of the highest scores
        return [SearchResult(chunk=self.chunks[i], score=float(scores[i])) for i in best]


if __name__ == "__main__":
    import sys

    retriever = Retriever()
    print(f"Loaded {len(retriever.chunks)} chunks from {DEFAULT_DB_PATH}\n")

    questions = sys.argv[1:] or [
        "What time does the library close on Saturday?",
        "Where can I swim?",                       # no shared words with the text
        "I feel stressed, who can I talk to?",     # meaning, not keywords
        "How do I get to the city centre?",
    ]
    for question in questions:
        print(f"Q: {question}")
        for r in retriever.search(question, top_k=3):
            print(f"   {r.score:.3f}  [chunk {r.chunk.id:>2}] {r.chunk.section}")
        print()
