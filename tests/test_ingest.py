import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from trustlens.demo import create_sample
from trustlens.ingest import read_pdf, split_text


class TestIngest(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(split_text("A B C D E F G H", 5, 2), ["A B C D E", "D E F G H"])

    def test_empty(self):
        self.assertEqual(split_text("  "), [])

    def test_invalid_step(self):
        with self.assertRaises(ValueError):
            split_text("A B C", 3, 3)

    def test_source_and_pages(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "policy.pdf"
            create_sample(path, 2026, "25,000")
            chunks = read_pdf(path)
            self.assertEqual([c["page"] for c in chunks], [1, 2])
            self.assertIn("25,000", chunks[0]["text"])
            self.assertIn("Friday", chunks[1]["text"])
            self.assertEqual(chunks[1]["source"], "policy.pdf")
