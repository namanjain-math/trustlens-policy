"""Local integration tests. No downloads and no access to your saved reports."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import pymupdf
from fastapi.testclient import TestClient

from trustlens.api import create_app
from trustlens.engine import PolicyEngine
from trustlens.history import save

CLAIM = "Interns receive a monthly stipend of INR 20,000."
NEW = CLAIM.replace("20,000", "25,000")


def pdf(*pages):
    with pymupdf.open() as doc:
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_text((60, 60), text)
        return doc.tobytes()


class Encoder:
    def encode(self, texts, **kwargs):
        if isinstance(texts, str):
            return np.array([1.0, 0.0])
        return np.array([[1.0, 0.0]] * len(texts))


class DashboardTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "test.db"
        self.factory = mock.Mock(
            side_effect=lambda chunks, days: PolicyEngine(chunks, days, Encoder(), (None, None))
        )
        self.client = TestClient(create_app(self.db, self.factory))
        self.addCleanup(self.client.close)

    def upload(self, items=None):
        items = items or [
            ("new.pdf", "2026-01-01", pdf(NEW)),
            ("old.pdf", "2024-01-01", pdf(CLAIM)),
        ]
        return self.client.post(
            "/collections",
            data={"title": "Test", "dates": json.dumps([x[1] for x in items])},
            files=[("files", (name, content, "application/pdf")) for name, _, content in items],
        )

    def check(self, key, day="2026-01-01", **options):
        return self.client.post(
            f"/verify?collection={key}", json={"claim": CLAIM, "as_of": day, **options}
        )

    def test_boundary_and_no_implicit_save(self):
        response = self.upload()
        self.assertEqual(response.status_code, 201)
        key = response.json()["id"]
        self.assertEqual(
            self.client.get(f"/versions?collection={key}").json()[0]["source"], "old.pdf"
        )
        for day, verdict in [
            ("2023-12-31", "Insufficient evidence"),
            ("2025-12-31", "Supported"),
            ("2026-01-01", "Outdated"),
        ]:
            result = self.check(key, day).json()
            self.assertEqual(result["report"]["verdict"], verdict)
            self.assertIsNone(result["id"])
        self.assertEqual(self.client.get("/activity").json(), [])
        self.factory.assert_not_called()

    def test_remove_preserves_report(self):
        key = self.upload().json()["id"]
        saved = self.check(key, save_history=True).json()
        self.assertEqual(self.client.delete(f"/collections/{key}").status_code, 200)
        self.assertEqual(self.check(key).status_code, 404)
        report = self.client.get(f"/history/{saved['id']}").json()
        self.assertEqual(report, saved["report"])
        self.assertEqual(report["versions"][1]["evidence"][0]["quote"], NEW)
        self.assertEqual(self.client.delete("/collections/0").status_code, 409)

    def test_invalid_pdf_does_not_insert_set(self):
        for bad in (b"hello", b"%PDF-broken", pdf("")):
            self.assertEqual(self.upload([("b.pdf", "2025-01-01", bad)]).status_code, 422)
        self.assertFalse(any(s["id"] for s in self.client.get("/collections").json()))

    def test_unique_filenames_and_dates(self):
        data = pdf(CLAIM)
        for name, day in [("A.pdf", "2026-01-01"), ("b.pdf", "2025-01-01"), ("b.pdf", "invalid")]:
            self.assertEqual(
                self.upload([("a.pdf", "2025-01-01", data), (name, day, data)]).status_code, 422
            )

    def test_skipped_page_and_citation(self):
        key = self.upload([("two.pdf", "2024-01-01", pdf("", CLAIM))]).json()["id"]
        result = self.check(key).json()["report"]
        self.assertEqual(result["versions"][0]["evidence"][0]["page"], 2)
        self.assertTrue(result["warnings"])

    def test_old_history_format(self):
        report = self.check(self.upload().json()["id"]).json()["report"]
        del report["collection"], report["elapsed_ms"]
        save(report, self.db)
        summary = self.client.get("/activity").json()[0]
        self.assertIsNone(summary["elapsed_ms"])
        self.assertNotIn("versions", summary)
        self.assertEqual(summary["collection"], "Legacy collection")

    @mock.patch(
        "trustlens.engine.classify",
        return_value=("entailment", {"entailment": 0.9, "neutral": 0.08, "contradiction": 0.02}),
    )
    def test_hybrid_reuses_model_but_switches_evidence(self, classify):
        self.assertFalse(self.client.get("/health").json()["hybrid_loaded"])
        for sentence, verdict in [(NEW, "Contradicted"), (CLAIM, "Supported")]:
            key = self.upload([("policy.pdf", "2024-01-01", pdf(sentence))]).json()["id"]
            result = self.check(key, mode="hybrid").json()["report"]
            self.assertEqual(result["verdict"], verdict)
            self.assertEqual(bool(result["warnings"]), sentence == NEW)
            self.assertEqual(result["versions"][0]["hits"][0]["quote"], sentence)
        self.factory.assert_called_once()
        self.assertTrue(self.client.get("/health").json()["hybrid_loaded"])
