"""
Tests for Step 4a: retrieval.

Offline: we build a tiny database in a temp folder with hand-made vectors,
and use a fake embed_query, so we know exactly which chunk SHOULD win.

Run from the repo root:
    python -m unittest tests.test_retriever -v
"""

import os
import tempfile
import unittest

import numpy as np

from rag.chunker import Chunk
from rag.embedder import normalize
from rag.retriever import Retriever
from rag.vector_store import VectorStore

# Three chunks, each pointing along a different direction in a 3D space.
CHUNKS = [
    Chunk(id=0, section="Library", text="## Library\nOpen until midnight."),
    Chunk(id=1, section="Sports", text="## Sports\nThere is a pool."),
    Chunk(id=2, section="Dining", text="## Dining\nThe Commons serves food."),
]
VECTORS = [normalize([1, 0, 0]), normalize([0, 1, 0]), normalize([0, 0, 1])]

# The fake "embedding model": maps each question to a known direction.
FAKE_QUERIES = {
    "library hours": normalize([0.9, 0.1, 0.0]),      # closest to Library
    "swimming": normalize([0.1, 0.9, 0.3]),           # Sports, then Dining
}


def fake_embed_query(question):
    return FAKE_QUERIES[question]


class TestRetriever(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = os.path.join(self.tmp.name, "test.db")
        with VectorStore(self.db_path) as store:
            store.save(CHUNKS, VECTORS, model="fake")
        self.retriever = Retriever(self.db_path, embed_query_fn=fake_embed_query)

    def tearDown(self):
        self.tmp.cleanup()

    def test_best_match_comes_first(self):
        results = self.retriever.search("library hours", top_k=1)
        self.assertEqual(results[0].chunk.section, "Library")

    def test_results_are_sorted_by_score(self):
        results = self.retriever.search("swimming", top_k=3)
        self.assertEqual([r.chunk.section for r in results], ["Sports", "Dining", "Library"])
        scores = [r.score for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_top_k_limits_results(self):
        self.assertEqual(len(self.retriever.search("swimming", top_k=2)), 2)

    def test_top_k_larger_than_db_returns_everything(self):
        self.assertEqual(len(self.retriever.search("swimming", top_k=50)), 3)

    def test_score_is_cosine_similarity(self):
        result = self.retriever.search("library hours", top_k=1)[0]
        expected = float(np.dot(FAKE_QUERIES["library hours"], VECTORS[0]))
        self.assertAlmostEqual(result.score, expected, places=5)

    def test_empty_database_gives_clear_error(self):
        empty = os.path.join(self.tmp.name, "empty.db")
        with self.assertRaises(RuntimeError) as ctx:
            Retriever(empty, embed_query_fn=fake_embed_query)
        self.assertIn("build_index", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
