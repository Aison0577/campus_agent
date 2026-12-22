"""
Tests for Step 2: chunking.

Run from the repo root:
    python -m unittest tests.test_chunker -v
"""

import unittest

from data.campus_info import CAMPUS_INFO
from rag.chunker import chunk_text, split_sections

SAMPLE = """
## Short Topic
Only one line here.

## Long Topic
Line one is a full sentence.
Line two is also a full sentence.
Line three is a sentence that wraps
onto the next line.
Line four ends the section.
"""


class TestSplitSections(unittest.TestCase):
    def test_one_section_per_heading(self):
        headings = [h for h, _ in split_sections(SAMPLE)]
        self.assertEqual(headings, ["Short Topic", "Long Topic"])

    def test_wrapped_lines_are_joined(self):
        _, lines = split_sections(SAMPLE)[1]
        self.assertIn("Line three is a sentence that wraps onto the next line.", lines)
        self.assertEqual(len(lines), 4)


class TestChunkText(unittest.TestCase):
    def test_short_section_stays_whole(self):
        chunks = chunk_text(SAMPLE, max_chars=1000)
        self.assertEqual(len(chunks), 2)

    def test_long_section_is_split_and_keeps_heading(self):
        chunks = [c for c in chunk_text(SAMPLE, max_chars=80) if c.section == "Long Topic"]
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertTrue(c.text.startswith("## Long Topic\n"))

    def test_overlap_repeats_last_line(self):
        chunks = [c for c in chunk_text(SAMPLE, max_chars=80, overlap_lines=1) if c.section == "Long Topic"]
        first_last_line = chunks[0].text.splitlines()[-1]
        second_first_line = chunks[1].text.splitlines()[1]
        self.assertEqual(first_last_line, second_first_line)

    def test_ids_are_sequential(self):
        chunks = chunk_text(CAMPUS_INFO)
        self.assertEqual([c.id for c in chunks], list(range(len(chunks))))

    def test_campus_chunks_respect_max_chars(self):
        for c in chunk_text(CAMPUS_INFO, max_chars=600):
            self.assertLessEqual(len(c.text), 600, f"chunk {c.id} is too long")

    def test_no_fact_is_lost(self):
        # Every original sentence line must appear in at least one chunk.
        all_chunk_text = "\n".join(c.text for c in chunk_text(CAMPUS_INFO))
        for _, lines in split_sections(CAMPUS_INFO):
            for line in lines:
                self.assertIn(line, all_chunk_text)


if __name__ == "__main__":
    unittest.main()
