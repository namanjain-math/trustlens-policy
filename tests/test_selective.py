"""Offline API tests. The fake model makes disagreement and fallback repeatable."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from fastapi.testclient import TestClient

from tests.test_dashboard import CLAIM, NEW, Encoder, pdf
from trustlens.api import create_app
from trustlens.engine import PolicyEngine
from trustlens.library import add_set, prepare


class SelectiveTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "checks.db"
        self.factory = mock.Mock(
            side_effect=lambda rows, dates: PolicyEngine(rows, dates, Encoder(), (None, None))
        )
        self.client = TestClient(create_app(self.db, self.factory))
        self.addCleanup(self.client.close)
        self.key = add_set(
            prepare(
                "Lab",
                [
                    ("old.pdf", "2024-01-01", pdf(CLAIM, "The internship lasts six months.")),
                    ("new.pdf", "2026-01-01", pdf(NEW, "The internship lasts six months.")),
                ],
            ),
            self.db,
        )
        patcher = mock.patch(
            "trustlens.engine.classify",
            return_value=(
                "entailment",
                {"entailment": 0.9, "neutral": 0.08, "contradiction": 0.02},
            ),
        )
        self.classify = patcher.start()
        self.addCleanup(patcher.stop)

    def post(self, claim=CLAIM, **options):
        payload = {"claim": claim, "as_of": "2026-01-01", "mode": "selective", "k": 1, **options}
        return self.client.post(f"/verify?collection={self.key}", json=payload)

    def test_selective_no_load(self):
        r = self.post().json()["report"]
        self.assertEqual((r["verdict"], r["route"], r["nli_pairs"]), ("Outdated", "rules", 0))
        self.assertFalse(self.client.get("/health").json()["hybrid_loaded"])
        self.factory.assert_not_called()

    def test_full_hybrid_disagreement_available(self):
        r = self.post(mode="hybrid").json()["report"]
        self.assertEqual(r["verdict"], "Outdated")
        self.assertEqual(r["nli_pairs"], 2)
        self.assertTrue(any("disagree" in w for w in r["warnings"]))
        self.assertEqual(self.classify.call_count, 2)

    def test_no_eligible_documents(self):
        r = self.post(as_of="2023-12-31").json()["report"]
        self.assertEqual((r["route"], r["versions"]), ("no_eligible_policy", []))
        self.assertTrue(r["warnings"])
        self.factory.assert_not_called()

    def test_conflict_cannot_be_overridden(self):
        self.key = add_set(
            prepare("Conflict", [("one.pdf", "2026-01-01", pdf(CLAIM, NEW))]), self.db
        )
        r = self.post().json()["report"]
        self.assertEqual(r["verdict"], "Review required")
        self.assertTrue(r["warnings"])
        self.factory.assert_not_called()

    def test_normalization_history_and_activity(self):
        original = "The internships lasts 12 months"
        reply = self.post(original, save_history=True).json()
        r = self.client.get("/history/" + str(reply["id"])).json()
        self.assertEqual(
            (r["claim"], r["checked_claim"]), (original, "The internship lasts 12 months.")
        )
        self.assertEqual(r["verdict"], "Contradicted")
        item = self.client.get("/activity").json()[0]
        self.assertEqual(
            (item["mode"], item["route"], item["nli_pairs"]), ("selective", "rules", 0)
        )
        self.factory.assert_not_called()

    def test_selective_fallback_keeps_mode(self):
        q = "Each intern meets a mentor every Friday."
        r = self.post(q, as_of="2025-12-31", k=2).json()["report"]
        self.assertEqual(
            (r["mode"], r["route"], r["nli_pairs"]), ("selective", "rules_then_hybrid", 2)
        )
        self.assertEqual([v["source"] for v in r["versions"]], ["old.pdf"])
        self.assertEqual(self.classify.call_count, 2)
        self.assertEqual(self.client.get("/activity").json(), [])

    def test_no_silent_failure(self):
        self.factory.side_effect = OSError("No local models")
        self.assertEqual(self.post("No matching rule.", save_history=True).status_code, 503)
        self.assertEqual(self.client.get("/activity").json(), [])

    def test_old_modes_and_opt_out(self):
        q = "The internship runs for six months."
        self.assertEqual(
            self.post(q, mode="rules").json()["report"]["verdict"], "Insufficient evidence"
        )
        self.assertEqual(
            self.post(q, mode="rules", normalize=True).json()["report"]["verdict"], "Supported"
        )
        self.assertEqual(
            self.post(q, normalize=False).json()["report"]["route"], "rules_then_hybrid"
        )
        self.assertEqual(self.post(mode="unknown").status_code, 422)

    def test_protected_wording(self):
        for q in (
            "The internship never lasts six months.",
            "The internship lasts up to 6 months.",
        ):
            r = self.post(q).json()["report"]
            self.assertEqual(r["checked_claim"], q)
            self.assertEqual(r["route"], "rules_then_hybrid")
