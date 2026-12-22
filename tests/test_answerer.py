"""
Tests for Step 4b: building the prompt and wiring retrieve -> generate.

Offline: a fake retriever and a fake "Gemini" that records what it was sent.
We test that the RIGHT information reaches the model, not what the model says.

Run from the repo root:
    python -m unittest tests.test_answerer -v
"""

import unittest

from agent.answerer import SYSTEM_PROMPT, answer_question, build_prompt
from rag.chunker import Chunk
from rag.retriever import SearchResult

RESULTS = [
    SearchResult(Chunk(5, "Library", "## Library\nSaturday 9:00 AM to 9:00 PM."), 0.65),
    SearchResult(Chunk(6, "Library", "## Library\nPrinting costs 0.10 units."), 0.64),
]


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def search(self, question, top_k=3):
        self.calls.append((question, top_k))
        return RESULTS[:top_k]


class TestBuildPrompt(unittest.TestCase):
    def test_contains_question_and_every_chunk(self):
        prompt = build_prompt("When does it close?", RESULTS)
        self.assertIn("QUESTION: When does it close?", prompt)
        for r in RESULTS:
            self.assertIn(r.chunk.text, prompt)

    def test_sources_are_numbered_and_named(self):
        prompt = build_prompt("q", RESULTS)
        self.assertIn("[Source 1: Library]", prompt)
        self.assertIn("[Source 2: Library]", prompt)

    def test_context_comes_before_question(self):
        prompt = build_prompt("q", RESULTS)
        self.assertLess(prompt.index("CONTEXT:"), prompt.index("QUESTION:"))


class TestAnswerQuestion(unittest.TestCase):
    def test_pipeline_wiring(self):
        sent = {}

        def fake_generate(system, prompt):
            sent["system"], sent["prompt"] = system, prompt
            return "  The library closes at 9:00 PM on Saturday.  "

        retriever = FakeRetriever()
        answer = answer_question("When does the library close?", retriever, top_k=2, generate_fn=fake_generate)

        self.assertEqual(retriever.calls, [("When does the library close?", 2)])
        self.assertEqual(sent["system"], SYSTEM_PROMPT)
        self.assertIn("Saturday 9:00 AM to 9:00 PM.", sent["prompt"])
        self.assertEqual(answer.sources, RESULTS)
        self.assertEqual(answer.prompt, sent["prompt"])
        self.assertIn("9:00 PM", answer.text)

    def test_system_prompt_demands_grounding(self):
        self.assertIn("ONLY", SYSTEM_PROMPT)
        self.assertIn("don't have that information", SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
