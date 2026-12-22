"""
Step 3a: Embedding.

An *embedding* is a list of numbers (a vector) that represents the MEANING
of a piece of text. Texts with similar meaning get vectors that point in a
similar direction, even if they use different words:

    "When does the library close?"   ->  [0.12, -0.03, 0.88, ...]
    "Hollis Library opening hours"   ->  [0.10, -0.01, 0.85, ...]   (close!)
    "Parking permits cost 120 units" ->  [-0.4,  0.67, 0.02, ...]   (far)

We measure "pointing in a similar direction" with COSINE SIMILARITY:
  1.0 = same meaning, 0 = unrelated. That is how search will work in Step 4.

Two kinds of embedding (Gemini optimises each differently):
  - embed_documents(): for the chunks we store   (task_type RETRIEVAL_DOCUMENT)
  - embed_query():     for the user's question   (task_type RETRIEVAL_QUERY)

Try it from the repo root (needs GEMINI_API_KEY in .env):
    python -m rag.embedder
"""

import os

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()  # reads GEMINI_API_KEY (and optional EMBEDDING_MODEL) from .env

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
# The model can return 3072 numbers per text. 768 is plenty for a small
# knowledge base, and makes the vectors 4x smaller to store.
EMBEDDING_DIM = 768
BATCH_SIZE = 100  # max texts per API request

_client: genai.Client | None = None


def get_client() -> genai.Client:
    """Create the Gemini client once and reuse it. It reads GEMINI_API_KEY from the environment."""
    global _client
    if _client is None:
        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        _client = genai.Client(
            http_options=types.HttpOptions(
                # Without a timeout a stuck request can hang forever; fail after 60 s instead.
                timeout=60_000,
                # Gemini sometimes answers "503 high demand" or "429 too many requests".
                # Retry with exponential backoff: wait ~1s, 2s, 4s, 8s between attempts.
                retry_options=types.HttpRetryOptions(
                    attempts=5,
                    initial_delay=1.0,
                    max_delay=16.0,
                    http_status_codes=[429, 500, 502, 503, 504],
                ),
            )
        )
    return _client


def normalize(vector) -> np.ndarray:
    """
    Scale a vector to length 1.
    Gemini only normalises full-size (3072) vectors, so when we ask for 768
    we do it ourselves. With unit-length vectors, cosine similarity is just
    a dot product: a @ b.
    """
    v = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def _embed(texts: list[str], task_type: str, client=None) -> list[np.ndarray]:
    client = client or get_client()
    vectors: list[np.ndarray] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBEDDING_DIM),
        )
        vectors.extend(normalize(e.values) for e in response.embeddings)
    return vectors


def embed_documents(texts: list[str], client=None) -> list[np.ndarray]:
    """Embed the chunks we want to store and search later."""
    return _embed(texts, "RETRIEVAL_DOCUMENT", client)


def embed_query(text: str, client=None) -> np.ndarray:
    """Embed a user question so it can be compared with the stored chunks."""
    return _embed([text], "RETRIEVAL_QUERY", client)[0]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """How similar two normalised vectors are: 1.0 = same meaning, ~0 = unrelated."""
    return float(a @ b)


if __name__ == "__main__":
    from data.campus_info import CAMPUS_INFO
    from rag.chunker import chunk_text

    chunks = chunk_text(CAMPUS_INFO)
    print(f"Embedding {len(chunks)} chunks with {EMBEDDING_MODEL} ...")
    doc_vectors = embed_documents([c.text for c in chunks])

    v = doc_vectors[0]
    print(f"Each vector has {len(v)} numbers. First 5 of chunk 0: {np.round(v[:5], 4).tolist()}")
    print(f"Length of the vector (should be 1.0): {np.linalg.norm(v):.4f}\n")

    # A sneak peek at Step 4: compare a question against every chunk.
    question = "What time does the library close on Saturday?"
    q = embed_query(question)
    scored = sorted(
        ((cosine_similarity(q, dv), c) for dv, c in zip(doc_vectors, chunks)),
        key=lambda pair: pair[0],
        reverse=True,
    )
    print(f"Question: {question}")
    print("Most similar chunks:")
    for score, c in scored[:3]:
        print(f"  {score:.3f}  [chunk {c.id}] {c.section}")
    print("Least similar chunk:")
    score, c = scored[-1]
    print(f"  {score:.3f}  [chunk {c.id}] {c.section}")
