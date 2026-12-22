"""
Tests for Step 3a: embedding.

These use a FAKE Gemini client, so they run offline and need no API key.
We are testing OUR logic (batching, normalising, task types), not Gemini.

Run from the repo root:
    python -m unittest tests.test_embedder -v
"""

import unittest
from types import SimpleNamespace

import numpy as np

from rag import embedder


class FakeModels:
    def __init__(self):
        self.calls = []  # remember every request so tests can inspect it

    def embed_content(self, model, contents, config):
        self.calls.append({"contents": contents, "task_type": config.task_type})
        # Return a vector of length 3 per text, e.g. "abc" -> [3, 4, 0]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[len(t), 4.0, 0.0]) for t in contents])


class FakeClient:
    def __init__(self):
        self.models = FakeModels()


class TestNormalize(unittest.TestCase):
    def test_result_has_length_one(self):
        v = embedder.normalize([3.0, 4.0])
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=6)
        np.testing.assert_allclose(v, [0.6, 0.8], rtol=1e-6)

    def test_zero_vector_does_not_crash(self):
        np.testing.assert_array_equal(embedder.normalize([0.0, 0.0]), [0.0, 0.0])


class TestEmbedding(unittest.TestCase):
    def test_one_vector_per_document_all_normalised(self):
        client = FakeClient()
        vectors = embedder.embed_documents(["abc", "hello"], client=client)
        self.assertEqual(len(vectors), 2)
        for v in vectors:
            self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=6)

    def test_task_types(self):
        client = FakeClient()
        embedder.embed_documents(["a"], client=client)
        embedder.embed_query("b", client=client)
        self.assertEqual(client.models.calls[0]["task_type"], "RETRIEVAL_DOCUMENT")
        self.assertEqual(client.models.calls[1]["task_type"], "RETRIEVAL_QUERY")

    def test_large_input_is_sent_in_batches(self):
        client = FakeClient()
        texts = [f"text {i}" for i in range(embedder.BATCH_SIZE + 5)]
        vectors = embedder.embed_documents(texts, client=client)
        self.assertEqual(len(vectors), len(texts))
        self.assertEqual([len(c["contents"]) for c in client.models.calls], [embedder.BATCH_SIZE, 5])

    def test_cosine_similarity(self):
        a = embedder.normalize([1.0, 0.0])
        b = embedder.normalize([0.0, 1.0])
        self.assertAlmostEqual(embedder.cosine_similarity(a, a), 1.0, places=6)
        self.assertAlmostEqual(embedder.cosine_similarity(a, b), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
