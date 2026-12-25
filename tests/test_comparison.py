"""Check the benchmark CLI logic with fictional data and offline model doubles."""

import io
from contextlib import redirect_stdout
from unittest import TestCase, mock

import benchmarks.metrics as lab
from benchmarks.compare import run_comparison
from tests.test_metrics import Encoder, demo
from trustlens.engine import PolicyEngine


class ComparisonTests(TestCase):
    def test_rules_without_model_loading(self):
        with (
            mock.patch.object(lab, "load_sample", side_effect=demo),
            mock.patch.object(lab, "model_engine") as load,
            redirect_stdout(io.StringIO()),
        ):
            runs = run_comparison(repeats=1)
        load.assert_not_called()
        self.assertEqual(
            [sum(row["correct"] for row in group) for group in runs.values()], [16, 19]
        )

    def test_route_counts_with_stub_models(self):
        def fake_engine(chunks, dates):
            return PolicyEngine(chunks, dates, Encoder(), (None, None))

        neutral = ("neutral", dict(neutral=0.8, entailment=0.1, contradiction=0.1))
        with (
            mock.patch.object(lab, "load_sample", side_effect=demo),
            mock.patch.object(lab, "model_engine", side_effect=fake_engine),
            mock.patch("trustlens.engine.classify", return_value=neutral),
            redirect_stdout(io.StringIO()),
        ):
            runs = run_comparison(models=True, repeats=1)
        self.assertEqual(len(runs), 5)
        counts = [sum(r["nli_pairs"] for r in rows) for rows in runs.values()]
        self.assertEqual(counts, [0, 0, 39, 39, 16])
        for a, b in zip(runs["Hybrid + normalisation"], runs["Selective"]):
            self.assertEqual(a["checked_text"], b["checked_text"])
