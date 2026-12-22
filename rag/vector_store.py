"""
Step 3b: Storing vectors in SQLite.

Embedding costs an API call. We don't want to re-embed every time the app
starts, so we save each chunk AND its vector in a database file.

Why SQLite?
  - It ships with Python (`import sqlite3`), so there is nothing to install or run.
  - The whole database is ONE file (campus.db) you can open, copy or delete.

How does a vector fit in a database?
  SQLite has no "vector" column type, but it has BLOB (raw bytes).
  A numpy float32 vector of 768 numbers is exactly 768 * 4 = 3072 bytes:
      save:  vector.tobytes()          -> bytes  -> BLOB column
      load:  np.frombuffer(blob, f32)  -> vector
  Dedicated vector databases (Chroma, pgvector, ...) do the same thing plus
  faster search indexes. For 21 chunks, plain SQLite + numpy is plenty.

Table layout (one row per chunk):
    id | section | text | embedding (BLOB) | dim | model
"""

import sqlite3
from pathlib import Path

import numpy as np

from rag.chunker import Chunk

# Always the project root, no matter where you run Python from (e.g. notepad/).
DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "campus.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id        INTEGER PRIMARY KEY,
    section   TEXT    NOT NULL,
    text      TEXT    NOT NULL,
    embedding BLOB    NOT NULL,
    dim       INTEGER NOT NULL,
    model     TEXT    NOT NULL
)
"""


def to_blob(vector) -> bytes:
    """numpy vector -> raw bytes for the BLOB column."""
    return np.asarray(vector, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    """Raw bytes from the BLOB column -> numpy vector."""
    return np.frombuffer(blob, dtype=np.float32)


class VectorStore:
    """
    A tiny wrapper around one SQLite file.

    Use it with `with` so the connection is always closed:
        with VectorStore() as store:
            store.save(chunks, vectors, model="gemini-embedding-001")
            chunks, matrix = store.load()
    """

    def __init__(self, db_path=DEFAULT_DB_PATH):
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)  # creates the file if it doesn't exist
        self.conn.execute(SCHEMA)
        self.conn.commit()

    # --- writing -------------------------------------------------------------

    def save(self, chunks: list[Chunk], vectors: list[np.ndarray], model: str) -> None:
        """Replace everything in the table with these chunks and vectors."""
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")

        rows = [(c.id, c.section, c.text, to_blob(v), len(v), model) for c, v in zip(chunks, vectors)]
        # `with self.conn` is a transaction: if anything fails, nothing is
        # written, so you never end up with half an index.
        with self.conn:
            self.conn.execute("DELETE FROM chunks")
            self.conn.executemany(
                "INSERT INTO chunks (id, section, text, embedding, dim, model) VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )

    # --- reading -------------------------------------------------------------

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def load(self) -> tuple[list[Chunk], np.ndarray]:
        """Return all chunks and a matrix with one vector per row (same order)."""
        rows = self.conn.execute("SELECT id, section, text, embedding FROM chunks ORDER BY id").fetchall()
        if not rows:
            return [], np.empty((0, 0), dtype=np.float32)
        chunks = [Chunk(id=r[0], section=r[1], text=r[2]) for r in rows]
        matrix = np.vstack([from_blob(r[3]) for r in rows])
        return chunks, matrix

    def stored_texts(self) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT text FROM chunks ORDER BY id")]

    def stored_model(self) -> str | None:
        row = self.conn.execute("SELECT model FROM chunks LIMIT 1").fetchone()
        return row[0] if row else None

    # --- cleanup -------------------------------------------------------------

    def close(self) -> None:
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
