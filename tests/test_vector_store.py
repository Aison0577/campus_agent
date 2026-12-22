"""
Tests for Step 3b: SQLite storage and the build pipeline.

Offline: no API key needed. The store uses an in-memory database
(":memory:") or a temporary file, so campus.db is never touched.

Run from the repo root:
    python -m unittest tests.test_vector_store -v
"""

import os
import tempfile
import unittest

import numpy as np

from rag.build_index import build_index
from rag.chunker import Chunk
from rag.vector_store import VectorStore, from_blob, to_blob


def make_data(n=3, dim=4):
    chunks = [Chunk(id=i, section=f"Section {i}", text=f"text {i}") for i in range(n)]
    vectors = [np.random.rand(dim).astype(np.float32) for _ in range(n)]
    return chunks, vectors


class TestBlob(unittest.TestCase):
    def test_round_trip(self):
        v = np.array([0.1, -0.5, 3.25], dtype=np.float32)
        blob = to_blob(v)
        self.assertEqual(len(blob), 3 * 4)  # 4 bytes per float32
        np.testing.assert_array_equal(from_blob(blob), v)


class TestVectorStore(unittest.TestCase):
    def test_empty_store(self):
        with VectorStore(":memory:") as store:
            chunks, matrix = store.load()
            self.assertEqual(store.count(), 0)
            self.assertEqual(chunks, [])
            self.assertIsNone(store.stored_model())

    def test_save_and_load_round_trip(self):
        chunks, vectors = make_data()
        with VectorStore(":memory:") as store:
            store.save(chunks, vectors, model="test-model")
            loaded_chunks, matrix = store.load()
        self.assertEqual(loaded_chunks, chunks)
        np.testing.assert_array_equal(matrix, np.vstack(vectors))

    def test_save_replaces_old_rows(self):
        with VectorStore(":memory:") as store:
            store.save(*make_data(n=5), model="m")
            store.save(*make_data(n=2), model="m")
            self.assertEqual(store.count(), 2)

    def test_mismatched_lengths_write_nothing(self):
        chunks, vectors = make_data(n=3)
        with VectorStore(":memory:") as store:
            with self.assertRaises(ValueError):
                store.save(chunks, vectors[:2], model="m")
            self.assertEqual(store.count(), 0)

    def test_data_survives_reopening_the_file(self):
        chunks, vectors = make_data()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = os.path.join(tmp, "test.db")
            with VectorStore(path) as store:
                store.save(chunks, vectors, model="m")
            with VectorStore(path) as store:  # a brand-new connection
                self.assertEqual(store.count(), 3)


class TestBuildIndex(unittest.TestCase):
    def test_second_build_skips_embedding(self):
        calls = []

        def fake_embed(texts):
            calls.append(len(texts))
            return [np.ones(4, dtype=np.float32) for _ in texts]

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = os.path.join(tmp, "test.db")
            self.assertTrue(build_index(path, embed_fn=fake_embed))                # embeds
            self.assertFalse(build_index(path, embed_fn=fake_embed))               # skips
            self.assertTrue(build_index(path, rebuild=True, embed_fn=fake_embed))  # forced
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
