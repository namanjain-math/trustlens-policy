"""Day 8. Run offline with python -m unittest discover -q."""

import tempfile
from datetime import date
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

from trustlens.demo import create_sample
from trustlens.ingest import read_pdf
from trustlens.visitor import SAMPLES, LIMIT, examples, read_uploads, check

DAY = date(2026, 1, 1)
CLAIM = "Interns receive a monthly stipend of INR 20,000."


class VisitorTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = examples()
        cls.policies = read_uploads(cls.files)

    def test_sources_match_generator(self):
        with tempfile.TemporaryDirectory() as tmp:
            for year, amount in [(2024, "20,000"), (2026, "25,000")]:
                name = f"policy_{year}.pdf"
                path = Path(tmp) / name
                create_sample(path, year, amount)
                self.assertEqual(read_pdf(path), read_pdf(SAMPLES / name))

    def test_date_boundary(self):
        for day, expected in [("2023-12-31", "Insufficient evidence"),
                              ("2025-12-31", "Supported"), ("2026-01-01", "Outdated")]:
            report = check(self.policies, CLAIM, date.fromisoformat(day))
            self.assertEqual(report["verdict"], expected)

    def test_other_uploads_are_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "new.pdf"
            create_sample(file, 2025, "31,000")
            other = read_uploads([(file.name, "2025-01-01", file.read_bytes())])
        self.assertEqual(check(other, CLAIM, DAY)["verdict"], "Contradicted")
        self.assertEqual(check(other, CLAIM.replace("20,000", "31,000"), DAY)["verdict"], "Supported")
        self.assertNotIn("new.pdf", str(check(self.policies, CLAIM, DAY)))

    def test_bad_uploads(self):
        for case in ([], self.files * 2, [("a.pdf", "2024-01-01", b"not pdf")],
                     [("a.pdf", "2024-01-01", b"%PDF-" + bytes(LIMIT))]):
            with self.assertRaises(ValueError):
                read_uploads(case)

    def test_duplicate_dates(self):
        with self.assertRaisesRegex(ValueError, "effective date"):
            read_uploads([self.files[0], ("second.pdf", self.files[0][1], self.files[1][2])])

    def test_selective_skips_models_on_exact_evidence(self):
        models = Mock(side_effect=AssertionError)
        result = check(self.policies, CLAIM, DAY, "selective", models)
        self.assertEqual(result["route"], "rules")
        models.assert_not_called()

    def test_no_predictions_on_unrecognised_fields(self):
        self.assertEqual(check(self.policies, "Interns receive housing.", DAY)["verdict"],
                         "Insufficient evidence")

    def test_skip_unreadable_pages(self):
        import pymupdf
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 50), CLAIM)
            pdf.new_page()
            with self.assertRaisesRegex(ValueError, "selectable"):
                read_uploads([("sample.pdf", "2025-01-01", pdf.tobytes())])
