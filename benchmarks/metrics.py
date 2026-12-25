"""TrustLens lab. Reads only the fictional demo. No API calls or history writes."""

import csv
import json
from datetime import date
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

from trustlens.engine import PolicyEngine, load_sample, model_engine
from trustlens.selective import normalize_duration

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("Supported", "Outdated", "Contradicted", "Insufficient evidence", "Review required")


def load_cases(split, path=ROOT / "benchmarks" / "claims.csv"):
    if split not in ("dev", "evaluation"):
        raise ValueError("Use dev or evaluation.")
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seen, ids = set(), set()
    for row in rows:
        key = (row["fixture"], row["as_of"], row["claim"].strip().casefold())
        if (
            row["id"] in ids
            or key in seen
            or row["expected"] not in LABELS
            or row["fixture"] not in ("demo", "conflict")
            or row["split"] not in ("dev", "evaluation")
            or not row["claim"].strip()
            or not row["reason"].strip()
        ):
            raise ValueError(f"Invalid or duplicate case {row['id']}")
        date.fromisoformat(row["as_of"])
        ids.add(row["id"])
        seen.add(key)
    cases = [r for r in rows if r["split"] == split]
    if not cases:
        raise ValueError("Empty split.")
    return cases


def make_engines(hybrid=False):
    chunks, dates = load_sample()
    if (
        dates != {"policy_2024.pdf": "2024-01-01", "policy_2026.pdf": "2026-01-01"}
        or len(chunks) != 4
    ):
        raise ValueError(
            "Use the original demo and effective dates. Custom sets belong in the dashboard."
        )
    for source, amount in (("policy_2024.pdf", "20,000"), ("policy_2026.pdf", "25,000")):
        pages = {c["page"]: c["text"] for c in chunks if c["source"] == source}
        if (
            f"monthly stipend of INR {amount}." not in pages.get(1, "")
            or "lasts six months" not in pages.get(1, "")
            or "every Friday" not in pages.get(2, "")
        ):
            raise ValueError("The demo text differs from the benchmark assumptions.")
    base = model_engine(chunks, dates) if hybrid else PolicyEngine(chunks, dates)
    # Separate in-memory stress test. The real 2026 PDF has only two pages.
    extra = dict(
        source="policy_2026.pdf",
        page=3,
        chunk_on_page=1,
        text="The monthly stipend is INR 20,000.",
    )
    conflict = PolicyEngine(chunks + [extra], dates, base.encoder, base.nli_pair)
    return {"demo": base, "conflict": conflict}


def run(cases, engines, normalize=False, k=1, repeats=1):
    if type(repeats) is not int or repeats < 1 or type(k) is not int or k < 1:
        raise ValueError("Use positive integers for repeats and k.")
    cases = list(cases)
    # Warm each fixture once. Exclude model loading and index creation from timings.
    for name in sorted({case["fixture"] for case in cases}):
        engines[name].check("The internship lasts six months.", "2026-01-01", k)
    output = []
    for case in cases:
        engine = engines[case["fixture"]]
        times = []
        for _ in range(repeats):
            start = perf_counter()
            text = normalize_duration(case["claim"]) if normalize else case["claim"]
            report = engine.check(text, case["as_of"], k)
            times.append(1000 * (perf_counter() - start))
        # The expected label is used only for scoring, never supplied to the engine.
        output.append(
            {
                **case,
                "checked_text": text,
                "mode": report["mode"],
                "normalized": normalize,
                "k": k,
                "repeats": repeats,
                "predicted": report["verdict"],
                "correct": report["verdict"] == case["expected"],
                "active": report["active_source"],
                "warnings": report["warnings"],
                "nli_pairs": sum(len(v["hits"]) for v in report["versions"]),
                "ms": median(times),
            }
        )
    return output


def evaluate(rows):
    """Rows are reference classes, columns are predictions. Zero denominators score 0."""
    if not rows:
        raise ValueError("Evaluate at least one case.")
    cm = [[0 for _ in LABELS] for _ in LABELS]
    for row in rows:
        i = LABELS.index(row["expected"])
        j = LABELS.index(row["predicted"])
        cm[i][j] += 1
    per_class = {}
    for i, label in enumerate(LABELS):
        tp = cm[i][i]
        support = sum(cm[i])
        predicted = sum(line[i] for line in cm)
        per_class[label] = dict(
            support=support,
            tp=tp,
            fp=predicted - tp,
            fn=support - tp,
            precision=tp / predicted if predicted else 0,
            recall=tp / support if support else 0,
            f1=2 * tp / (support + predicted) if support + predicted else 0,
        )
    n = len(rows)
    return dict(
        n=n,
        labels=list(LABELS),
        matrix=cm,
        per_class=per_class,
        accuracy=sum(p["tp"] for p in per_class.values()) / n,
        macro_f1=sum(p["f1"] for p in per_class.values()) / len(LABELS),
        weighted_f1=sum(p["f1"] * p["support"] for p in per_class.values()) / n,
    )


def summarize(rows):
    scores = evaluate(rows)
    times = sorted(r["ms"] for r in rows)
    print(
        f"{len(rows)} cases | Accuracy {scores['accuracy']:.1%} | Macro F1 {scores['macro_f1']:.3f} | Weighted F1 {scores['weighted_f1']:.3f}"
    )
    print(f"Warm median {median(times):.3f} ms | p95 {times[ceil(0.95 * len(times)) - 1]:.3f} ms")
    print(f"{'Label':23} {'Count':>5} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    for name, p in scores["per_class"].items():
        print(
            f"{name:23} {p['support']:5} {p['precision']:10.3f} {p['recall']:8.3f} {p['f1']:8.3f}"
        )


def compare(before, after):
    a, b = ({r["id"]: r for r in group} for group in (before, after))
    if set(a) != set(b) or len(a) != len(before) or len(b) != len(after):
        raise ValueError("Compare the same unique IDs.")
    changes = []
    for key, old in a.items():
        new = b[key]
        if any(
            old[field] != new[field] for field in ("claim", "as_of", "fixture", "expected", "k")
        ):
            raise ValueError("Inputs, labels and retrieval depth must match.")
        if old["predicted"] != new["predicted"]:
            outcome = (
                "fixed" if new["correct"] else "regressed" if old["correct"] else "still wrong"
            )
            changes.append((key, outcome, old["predicted"], new["predicted"]))
    return changes


def export(runs):
    from datetime import datetime, timezone

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = ROOT / "output" / f"benchmark-{stamp}.json"
    path.parent.mkdir(exist_ok=True)
    data = {name: {"metrics": evaluate(rows), "cases": rows} for name, rows in runs.items()}
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    return path


if __name__ == "__main__":
    summarize(run(load_cases("dev"), make_engines()))
