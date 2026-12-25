"""All metric tests are offline. No user data or model downloads are needed."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

import benchmarks.metrics as lab
from trustlens.engine import PolicyEngine


def demo():
    chunks, dates = [], {}
    for year, amount in [(2024, "20,000"), (2026, "25,000")]:
        source = f"policy_{year}.pdf"
        dates[source] = f"{year}-01-01"
        pages = [
            f"Interns receive a monthly stipend of INR {amount}. The internship lasts six months.",
            "Each intern meets a mentor every Friday.",
        ]
        for page, text in enumerate(pages, 1):
            chunks.append(dict(source=source, page=page, chunk_on_page=1, text=text))
    return chunks, dates


class Encoder:
    def encode(self, text, **kwargs):
        return (
            np.array([1.0, 0.0]) if isinstance(text, str) else np.tile([1.0, 0.0], (len(text), 1))
        )


class BenchmarkTests(TestCase):
    def setUp(self):
        self.dev = lab.load_cases("dev")
        with mock.patch.object(lab, "load_sample", side_effect=demo):
            self.engines = lab.make_engines()

    def test_splits(self):
        other = lab.load_cases("evaluation")
        self.assertEqual((len(self.dev), len(other)), (12, 24))
        for group in [self.dev, other]:
            self.assertEqual({c["expected"] for c in group}, set(lab.LABELS))
        self.assertFalse({c["id"] for c in self.dev} & {c["id"] for c in other})

    def test_matrix_and_averages(self):
        rows = [
            dict(expected=a, predicted=b)
            for a, b in [
                ("Supported", "Supported"),
                ("Supported", "Outdated"),
                ("Contradicted", "Supported"),
            ]
        ]
        stats = lab.evaluate(rows)
        self.assertEqual(stats["matrix"][0][1], 1)
        self.assertEqual(stats["matrix"][1][0], 0)
        self.assertAlmostEqual(stats["accuracy"], 1 / 3)
        self.assertAlmostEqual(stats["per_class"]["Supported"]["f1"], 0.5)
        self.assertAlmostEqual(stats["macro_f1"], 0.1)
        self.assertAlmostEqual(stats["weighted_f1"], 1 / 3)
        self.assertEqual(stats["per_class"]["Contradicted"]["precision"], 0)

    def test_invalid_scores(self):
        with self.assertRaises(ValueError):
            lab.evaluate([])
        with self.assertRaises(ValueError):
            lab.evaluate([dict(expected="Supported", predicted="Maybe")])

    def test_reference_is_not_used_for_inference(self):
        case = self.dev[0]
        a, b = lab.run([case, dict(case, expected="Contradicted")], self.engines)
        self.assertEqual(a["predicted"], b["predicted"])
        self.assertNotEqual(a["correct"], b["correct"])

    def test_conflict_is_isolated(self):
        rows = lab.run(self.dev, self.engines)
        self.assertEqual(rows[-1]["predicted"], "Review required")
        self.assertEqual(len(self.engines["demo"].chunks), 4)
        self.assertEqual(rows[1]["predicted"], "Outdated")

    def test_preserve_negation_conditions_units(self):
        for s in [
            "The internship never lasts 6 months.",
            "The internship lasts up to 6 months.",
            "The internship lasts 6 months if approved.",
            "The internship lasts 6 weeks.",
            "The internship lasts 6 months and includes meals.",
        ]:
            self.assertEqual(lab.normalize_duration(s), s)

    def test_compare_typo(self):
        raw = lab.run(self.dev, self.engines)
        revised = lab.run(self.dev, self.engines, normalize=True)
        self.assertEqual(raw[5]["claim"], revised[5]["claim"])
        self.assertEqual(revised[5]["predicted"], "Supported")
        self.assertEqual(revised[6]["predicted"], "Contradicted")
        self.assertEqual(revised[5]["checked_text"], "The internship lasts 6 months.")
        self.assertTrue(any(x[0] == "D06" and x[1] == "fixed" for x in lab.compare(raw, revised)))
        with self.assertRaises(ValueError):
            lab.compare(raw, revised[:-1])

    @mock.patch(
        "trustlens.engine.classify",
        return_value=("entailment", {"entailment": 0.9, "neutral": 0.07, "contradiction": 0.03}),
    )
    def test_hybrid_disagreement(self, _):
        engine = PolicyEngine(*demo(), Encoder(), (None, None))
        result = lab.run([self.dev[1]], {"demo": engine}, k=1)[0]
        self.assertEqual(result["predicted"], "Outdated")
        self.assertEqual(result["nli_pairs"], 2)
        self.assertTrue(result["warnings"])

    def test_export(self):
        with TemporaryDirectory() as folder, mock.patch.object(lab, "ROOT", Path(folder)):
            path = lab.export({"rules": lab.run(self.dev, self.engines)})
            self.assertEqual(
                json.loads(path.read_text(encoding="utf8"))["rules"]["metrics"]["n"], 12
            )
