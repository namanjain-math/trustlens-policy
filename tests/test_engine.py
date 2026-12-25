"""Run with python -m unittest -v tests.test_engine. No model downloads."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from trustlens.engine import PolicyEngine, decide, fact, timeline
from trustlens.history import get_check, recent, save


def passage(source, text, page=1):
    return {"source": source, "text": text, "page": page, "chunk_on_page": 1}


def example():
    # Filenames intentionally sort in the opposite order from dates.
    return [
        passage("a.pdf", "The monthly stipend is ₹35,000."),
        passage("z.pdf", "Interns receive a monthly stipend of INR 28,000."),
    ], {"a.pdf": "2025-08-01", "z.pdf": "2022-04-01"}


CLAIM = "Interns receive Rs. 28,000 per month."


class EngineTests(TestCase):
    def setUp(self):
        self.rows, self.dates = example()
        self.engine = PolicyEngine(self.rows, self.dates)

    def test_history_changes_on_effective_date(self):
        self.assertEqual(self.engine.check(CLAIM, "2025-07-31")["verdict"], "Supported")
        result = self.engine.check(CLAIM, "2025-08-01")
        self.assertEqual(result["verdict"], "Outdated")
        self.assertEqual(result["active_source"], "a.pdf")
        self.assertEqual(result["versions"][-1]["evidence"][0]["value"], 35000)

    def test_no_future_leak(self):
        result = self.engine.check(CLAIM, "2020-01-01")
        self.assertEqual(result["verdict"], "Insufficient evidence")
        self.assertEqual(result["versions"], [])

    def test_never_supported(self):
        self.assertEqual(
            self.engine.check("Monthly stipend is INR 7000", "2026-01-01")["verdict"],
            "Contradicted",
        )

    def test_missing_field(self):
        self.rows[0]["text"] = "Interns have a mentor."
        self.assertEqual(
            PolicyEngine(self.rows, self.dates).check(CLAIM, "2026-01-01")["verdict"],
            "Insufficient evidence",
        )

    def test_ambiguous_dates(self):
        with self.assertRaises(ValueError):
            timeline(self.rows, dict.fromkeys(self.dates, "2020-01-01"), "2026-01-01")
        with self.assertRaises(ValueError):
            timeline(self.rows, {}, "2026-01-01")

    def test_conflict(self):
        self.rows.append(passage("a.pdf", "The monthly stipend is INR 28,000.", 3))
        report = PolicyEngine(self.rows, self.dates).check(CLAIM, "2026-01-01")
        self.assertEqual(report["verdict"], "Review required")
        self.assertEqual(len(report["versions"][-1]["evidence"]), 2)

    def test_more_than_two_editions(self):
        self.assertEqual(decide("contradiction", ["entailment", "neutral"]), "Outdated")
        self.assertEqual(decide("neutral", ["entailment"]), "Insufficient evidence")

    def test_units_and_conditions(self):
        for text in [
            "Interns receive a monthly stipend of up to INR 25,000.",
            "The monthly stipend is INR 50,000 for senior interns.",
            "Interns receive INR 20,000 per year.",
            "Monthly stipend is USD 100.",
            "The monthly stipend is INR 30,00.",
        ]:
            self.assertIsNone(fact(text))

    def test_duration_and_indian_format(self):
        self.assertEqual(
            fact("The internship lasts six months."), fact("Internship lasts 6 months.")
        )
        self.assertEqual(fact("Monthly stipend is ₹1,25,000."), ("monthly_inr", 125000))

    def test_empty_claim(self):
        with self.assertRaises(ValueError):
            self.engine.check("  ", "2025-01-01")

    @patch("trustlens.engine.classify", return_value=("entailment", {"entailment": 0.865}))
    def test_model_disagreement_keeps_warning(self, mock):
        class TestEncoder:
            def encode(self, data, **kwargs):
                return (
                    np.array([[1.0, 0.0]] * len(data))
                    if isinstance(data, list)
                    else np.array([1.0, 0.0])
                )

        engine = PolicyEngine(self.rows, self.dates, TestEncoder(), (None, None))
        report = engine.check(CLAIM, "2025-10-01", k=1)
        self.assertEqual(report["verdict"], "Outdated")
        self.assertEqual(mock.call_count, 2)
        self.assertTrue(any("disagree" in w for w in report["warnings"]))


class HistoryTests(TestCase):
    def test_snapshot_and_order(self):
        with TemporaryDirectory() as folder:
            db = Path(folder) / "checks.sqlite3"
            engine = PolicyEngine(*example())
            old = engine.check(CLAIM, "2024-01-01")
            first = save(old, db)
            second = save(engine.check(CLAIM, "2026-01-01"), db)
            self.assertEqual(recent(1, db)[0]["id"], second)
            self.assertEqual(get_check(first, db), old)
            self.assertIsNone(get_check(100, db))


class APITests(TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        from trustlens.api import create_app

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        def load_example(key, db):
            chunks, dates = example()
            return dict(
                title="Example",
                chunks=chunks,
                dates=dates,
                documents=[
                    dict(source=name, effective=day, skipped=[])
                    for name, day in sorted(dates.items(), key=lambda pair: pair[1])
                ],
            )

        self.client = TestClient(
            create_app(Path(temp.name) / "db.sqlite3", collection_loader=load_example)
        )
        self.addCleanup(self.client.close)

    def test_versions_and_health(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ok")
        self.assertEqual(self.client.get("/versions").json()[0]["source"], "z.pdf")

    def test_save_only_on_request(self):
        body = {"claim": CLAIM, "as_of": "2026-01-01"}
        response = self.client.post("/verify", json=body).json()
        self.assertEqual(response["report"]["verdict"], "Outdated")
        self.assertEqual(self.client.get("/history").json(), [])
        body["save_history"] = True
        saved = self.client.post("/verify", json=body).json()
        self.assertEqual(self.client.get("/history/1").json(), saved["report"])
        self.assertEqual(self.client.get("/history/99").status_code, 404)

    def test_bad_request(self):
        response = self.client.post("/verify", json={"claim": " ", "as_of": "2026-14-41"})
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    main()
