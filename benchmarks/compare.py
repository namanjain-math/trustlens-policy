"""Repeat the benchmark on the fictional policies, without the API or SQLite."""

import argparse
from datetime import date
from types import SimpleNamespace

import benchmarks.metrics as lab
from trustlens.selective import verify_claim


class SelectiveEngine:
    """Adapt the dashboard's routing function to the benchmark's check method."""

    def __init__(self, rules, hybrid):
        self.rules = rules
        self.hybrid = hybrid

    def check(self, claim, as_of, k):
        # lab.run has already applied the same normalisation as for Hybrid.
        request = SimpleNamespace(
            claim=claim, as_of=date.fromisoformat(as_of), k=k, mode="selective", normalize=False
        )
        return verify_claim(request, self.rules, self.hybrid.check)


def run_comparison(models=False, repeats=3):
    cases = lab.load_cases("evaluation")
    rules = lab.make_engines()
    runs = {}

    def record(name, engines, normalize):
        rows = lab.run(cases, engines, normalize=normalize, k=1, repeats=repeats)
        runs[name] = rows
        metrics = lab.evaluate(rows)
        correct = sum(row["correct"] for row in rows)
        pairs = sum(row["nli_pairs"] for row in rows)
        print(
            f"{name:<23} {correct}/{len(rows)}   {metrics['accuracy']:6.2%}   "
            f"{metrics['macro_f1']:.3f}   {metrics['weighted_f1']:.3f}   {pairs:>4}"
        )

    print("Strategy                Right  Accuracy  Macro   Weighted  Pairs")
    record("Rules", rules, False)
    record("Rules + normalisation", rules, True)
    if models:
        hybrid = lab.make_engines(hybrid=True)
        selective = {name: SelectiveEngine(rules[name], engine) for name, engine in hybrid.items()}
        record("Hybrid", hybrid, False)
        record("Hybrid + normalisation", hybrid, True)
        record("Selective", selective, True)
        before, after = runs["Hybrid + normalisation"], runs["Selective"]
        changes = lab.compare(before, after)
        warnings = {r["id"]: r["warnings"] for r in before}
        print("Changed verdicts", [c[0] for c in changes])
        print("Changed warnings", [r["id"] for r in after if r["warnings"] != warnings[r["id"]]])
        full = sum(r["nli_pairs"] for r in before)
        used = sum(r["nli_pairs"] for r in after)
        if full:
            print(f"Reduction in NLI pairs per pass {(full - used) / full:.2%}")
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        action="store_true",
        help="Include Hybrid and Selective. Requires the model dependencies and weights.",
    )
    args = parser.parse_args()
    print("Saved", lab.export(run_comparison(models=args.models)))
