"""
Tests for Step 1: can other code fetch the campus string correctly?

Run from the repo root:
    python -m unittest tests.test_campus_info -v
"""

import unittest

from data.campus_info import CAMPUS_INFO


class TestCampusInfo(unittest.TestCase):
    def test_is_non_empty_string(self):
        self.assertIsInstance(CAMPUS_INFO, str)
        self.assertGreater(len(CAMPUS_INFO.strip()), 0)

    def test_has_expected_sections(self):
        sections = [s for s in CAMPUS_INFO.split("## ") if s.strip()]
        self.assertEqual(len(sections), 15)

    def test_every_section_has_heading_and_body(self):
        sections = [s for s in CAMPUS_INFO.split("## ") if s.strip()]
        for section in sections:
            lines = section.strip().splitlines()
            heading = lines[0]
            self.assertTrue(heading, "section is missing a heading")
            self.assertGreater(len(lines), 1, f"section '{heading}' has no body")

    def test_contains_known_facts(self):
        # Facts we will later expect the RAG system to retrieve.
        for fact in ["Hollis Library", "extension 9999", "NIT-Secure", "Night Owl Kitchen"]:
            self.assertIn(fact, CAMPUS_INFO)


if __name__ == "__main__":
    unittest.main()
