"""
Step 3b: The indexing pipeline, glued together.

    CAMPUS_INFO --chunk--> chunks --embed--> vectors --save--> campus.db

It's smart about cost: if campus.db already holds exactly the same chunk
texts, embedded with the same model, it skips the API calls entirely.
Edit data/campus_info.py and it re-embeds automatically.

Run from the repo root:
    python -m rag.build_index            # build, or skip if up to date
    python -m rag.build_index --rebuild  # force re-embedding
"""

import argparse
import os

from data.campus_info import CAMPUS_INFO
from rag.chunker import chunk_text
from rag.embedder import EMBEDDING_MODEL, embed_documents
from rag.vector_store import DEFAULT_DB_PATH, VectorStore


def build_index(db_path=DEFAULT_DB_PATH, rebuild: bool = False, embed_fn=embed_documents) -> bool:
    """
    Make sure the database matches the current campus text.
    Returns True if it (re-)embedded, False if it was already up to date.
    `embed_fn` is swappable so tests can use a fake instead of Gemini.
    """
    chunks = chunk_text(CAMPUS_INFO)
    texts = [c.text for c in chunks]

    with VectorStore(db_path) as store:
        up_to_date = store.stored_texts() == texts and store.stored_model() == EMBEDDING_MODEL
        if up_to_date and not rebuild:
            print(f"Index is up to date ({store.count()} chunks). No API calls made.")
            return False

        print(f"Embedding {len(chunks)} chunks with {EMBEDDING_MODEL} ...")
        vectors = embed_fn(texts)
        store.save(chunks, vectors, model=EMBEDDING_MODEL)
        print(f"Saved {store.count()} chunks to {db_path}")
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chunk, embed and store the campus text.")
    parser.add_argument("--rebuild", action="store_true", help="re-embed even if nothing changed")
    args = parser.parse_args()

    build_index(rebuild=args.rebuild)

    with VectorStore() as store:
        chunks, matrix = store.load()
    print(f"\nDatabase file : {DEFAULT_DB_PATH} ({os.path.getsize(DEFAULT_DB_PATH) / 1024:.0f} KB)")
    print(f"Loaded back   : {len(chunks)} chunks, matrix shape {matrix.shape}")
