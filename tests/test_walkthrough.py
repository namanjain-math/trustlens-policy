"""Compare the public walkthrough with freshly extracted fictional PDFs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from benchmarks import metrics
from trustlens.demo import create_sample
from trustlens.ingest import read_pdf

ROOT = Path(__file__).resolve().parents[1]


class WalkthroughTests(TestCase):
    def test_public_examples_match_rules(self):
        html = (ROOT / "docs/index.html").read_text(encoding="utf-8")
        decoder = json.JSONDecoder()
        claims, _ = decoder.raw_decode(html.split("const claims=", 1)[1])
        reports, _ = decoder.raw_decode(html.split("const reports=", 1)[1])
        self.assertEqual((len(claims), len(reports)), (6, 6))
        dates = json.loads((ROOT / "trustlens/editions.json").read_text())
        chunks = []
        with TemporaryDirectory() as folder:
            for year, amount in [(2024, "20,000"), (2026, "25,000")]:
                pdf = Path(folder) / f"policy_{year}.pdf"
                create_sample(pdf, year, amount)
                chunks.extend(read_pdf(pdf))
        with mock.patch.object(metrics, "load_sample", return_value=(chunks, dates)):
            engines = metrics.make_engines()
        for index, claim in enumerate(claims):
            engine = engines["conflict" if index == 5 else "demo"]
            self.assertEqual(len(reports[index]), 3)
            for i, day in enumerate(["2023-12-31", "2025-12-31", "2026-01-01"]):
                with self.subTest(scenario=index, date=day):
                    report = engine.check(claim, day, 1)
                    cards = []
                    for edition in reversed(report["versions"]):
                        quotes = [[e["page"], e["quote"], e["label"]] for e in edition["evidence"]]
                        cards.append([edition["source"], edition["effective"], quotes])
                    self.assertEqual([report["verdict"], cards], reports[index][i])
