"""Offline regression tests. None of these measure model accuracy."""

import unittest

import numpy as np

from trustlens.nli import compare_amount, label_scores, sample_stipend
from trustlens.retrieval import search


class FixedEncoder:
    def encode(self, text, **kwargs):
        return np.array([1.0, 0.0])


class RetrievalTests(unittest.TestCase):
    def test_rank_keeps_source(self):
        rows = [{"source": "a"}, {"source": "b"}]
        vectors = np.array([[0.0, 1.0], [1.0, 0.0]])
        hits = search("pay", rows, vectors, FixedEncoder(), k=1)
        self.assertEqual(hits, [(1.0, rows[1])])

    def test_mismatched_rows(self):
        with self.assertRaises(ValueError):
            search("pay", [], np.eye(2), FixedEncoder())

    def test_label_order(self):
        labels = {0: "NEUTRAL", 1: "CONTRADICTION", 2: "ENTAILMENT"}
        scores = label_scores(labels, [0.1, 0.8, 0.1])
        self.assertEqual(scores["contradiction"], 0.8)

    def test_unrecognized_labels(self):
        with self.assertRaises(ValueError):
            label_scores({0: "A", 1: "B", 2: "C"}, [0.2, 0.3, 0.5])

    def test_exact_stipend(self):
        sentence = "Interns receive a monthly stipend of INR 25,000."
        self.assertEqual(sample_stipend(sentence), 25000)
        self.assertEqual(compare_amount(sentence, 25000), "entailment")
        self.assertEqual(compare_amount(sentence, 20000), "contradiction")

    def test_abstain(self):
        sentence = "Interns receive a monthly stipend of INR 25,000."
        for text in [
            "Interns meet mentors.",
            "A bonus of INR 25,000.",
            sentence + " " + sentence,
            "Some " + sentence,
        ]:
            self.assertEqual(compare_amount(text, 20000), "review")


if __name__ == "__main__":
    unittest.main()
