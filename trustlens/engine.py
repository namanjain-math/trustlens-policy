"""Date-aware verification for one family of replacement policies at a time."""

import json
import re
from datetime import date
from pathlib import Path

from trustlens.nli import classify, load_nli
from trustlens.retrieval import build_index, load_chunks, search

ROOT = Path(__file__).resolve().parents[1]


def load_sample():
    chunks = load_chunks(ROOT / "output" / "chunks.json")
    dates = json.loads((ROOT / "trustlens" / "editions.json").read_text(encoding="utf-8"))
    return chunks, dates


def timeline(chunks, dates, as_of):
    """Require explicit dates so a missing edition cannot silently change the answer."""
    cutoff = date.fromisoformat(as_of)
    sources = {row["source"] for row in chunks}
    if not sources or sources != set(dates):
        raise ValueError("Supply one date per PDF and at least one chunk from each PDF.")
    ordered = sorted((date.fromisoformat(day), source) for source, day in dates.items())
    if len({day for day, _ in ordered}) != len(ordered):
        raise ValueError("Two versions share an effective date. Resolve their order first.")
    return [source for day, source in ordered if day <= cutoff]


def decide(current, previous):
    """previous is a list of older labels, ordered from oldest to newest."""
    if current == "review":
        return "Review required"
    if current == "entailment":
        return "Supported"
    if current == "contradiction":
        if "entailment" in previous:
            return "Outdated"
        return "Contradicted"
    if current == "neutral":
        return "Insufficient evidence"
    raise ValueError("Unknown evidence label.")


# Keep the grammar narrow. Treat a cap, range, negation or extra condition as ambiguous.
NUMBER = r"(?:[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d?(?:,\d{2})+,\d{3}|0|[1-9]\d*)"
MONEY = r"(?:INR|₹|Rs\.?)\s*(" + NUMBER + r")"
PAY = re.compile(
    r"(?:Interns (?:currently )?receive a monthly stipend of "
    + MONEY
    + r"|(?:The )?(?:current )?monthly stipend (?:is|of) "
    + MONEY
    + r"|Interns (?:currently )?receive "
    + MONEY
    + r" (?:per|a|each) month)",
    re.I,
)
DURATION = re.compile(
    r"(?:The )?internship lasts (\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve) months?",
    re.I,
)
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def fact(sentence):
    """Return a comparable field and value, or None for unsupported wording."""
    text = " ".join(sentence.split()).removesuffix(".")
    pay = PAY.fullmatch(text)
    if pay:
        number = next(value for value in pay.groups() if value is not None)
        return "monthly_inr", int(number.replace(",", ""))
    duration = DURATION.fullmatch(text)
    if duration:
        n = duration.group(1).lower()
        return "duration_months", int(n) if n.isdecimal() else WORDS.index(n)
    return None


def extract_facts(text):
    # The sample PDF puts its title and first sentence on one line.
    text = re.sub(
        r"^TRUSTLENS\s*/\s*FICTIONAL INTERNSHIP POLICY\s*/\s*\d{4}\s+Stipend and duration\s+",
        "",
        text,
        flags=re.I,
    )
    values = []
    for sentence in re.split(r"(?<!Rs\.)(?<=[.!?])\s+|\n+", text.strip()):
        item = fact(sentence)
        if item:
            values.append((item[0], item[1], sentence))
    return values


def combine(labels):
    """Neutral passages add no support. Conflicting decisive evidence needs review."""
    decisive = set(labels) - {"neutral"}
    if not decisive:
        return "neutral"
    if "review" in decisive or len(decisive) > 1:
        return "review"
    return decisive.pop()


def citation(row):
    return {key: row[key] for key in ("source", "page", "chunk_on_page")}


def rule_evidence(rows, target):
    """Scan every chunk in a version for explicit facts in the same field."""
    field, wanted = target
    evidence = []
    for row in rows:
        for key, value, quote in extract_facts(row["text"]):
            if key == field:
                label = "entailment" if wanted == value else "contradiction"
                evidence.append(
                    {
                        **citation(row),
                        "quote": quote,
                        "field": field,
                        "value": value,
                        "label": label,
                    }
                )
    return evidence


class PolicyEngine:
    def __init__(self, chunks, dates, encoder=None, nli_pair=None):
        self.dates = dict(dates)
        self.chunks = [dict(c) for c in chunks]
        self.encoder = encoder
        self.nli_pair = nli_pair
        self.groups = {s: [] for s in self.dates}
        timeline(self.chunks, self.dates, "9999-12-31")
        for row in self.chunks:
            self.groups[row["source"]].append(row)
        self.vectors = {}
        if encoder is not None:
            for source, rows in self.groups.items():
                self.vectors[source] = build_index(rows, encoder)

    def check(self, claim, as_of, k=2):
        claim = claim.strip()
        if not claim or type(k) is not int or k < 1:
            raise ValueError("Enter a nonempty claim and a positive integer k.")
        sources = timeline(self.chunks, self.dates, as_of)
        target = fact(claim)
        report = {
            "claim": claim,
            "as_of": as_of,
            "k_per_version": k,
            "mode": "hybrid" if self.encoder is not None else "rules",
            "active_source": sources[-1] if sources else None,
            "verdict": "Insufficient evidence",
            "versions": [],
            "warnings": [],
        }
        if not sources:
            report["warnings"].append("No policy in this collection was effective by this date.")
            return report
        if target is None and self.encoder is None:
            report["warnings"].append(
                "The offline rules cannot parse this claim. Try hybrid mode."
            )
        for source in sources:
            rows = self.groups[source]
            exact = rule_evidence(rows, target) if target else []
            hits = []
            if self.encoder is not None:
                if self.nli_pair is None:
                    raise ValueError("Hybrid mode needs both a tokenizer and an NLI model.")
                ranked = search(claim, rows, self.vectors[source], self.encoder, k)
                for similarity, row in ranked:
                    try:
                        prediction, scores = classify(row["text"], claim, *self.nli_pair)
                    except ValueError as error:
                        report["warnings"].append(f"{source} p.{row['page']}: {error}")
                        prediction, scores = "review", {}
                    hits.append(
                        {
                            **citation(row),
                            "quote": row["text"],
                            "cosine": similarity,
                            "prediction": prediction,
                            "scores": scores,
                        }
                    )
            if exact:
                label = combine(e["label"] for e in exact)
                basis = "explicit field"
                for hit in hits:
                    same = [e for e in exact if citation(e) == citation(hit)]
                    if any(e["label"] != hit["prediction"] for e in same):
                        report["warnings"].append(
                            f"{source} p.{hit['page']}: NLI and explicit field disagree. Review the cited text."
                        )
            elif target or re.search(r"\d|₹|\bINR\b", claim, re.I):
                # Do not let a numeric mismatch slip through on a high model score.
                label = "review" if any(h["prediction"] != "neutral" for h in hits) else "neutral"
                basis = "no comparable numeric field"
            elif hits:
                label = combine(h["prediction"] for h in hits)
                basis = "NLI on retrieved passages"
            else:
                label, basis = "neutral", "outside offline rules"
            if label == "review":
                report["warnings"].append(
                    f"{source}: evidence is conflicting or needs manual checking."
                )
            report["versions"].append(
                {
                    "source": source,
                    "effective": self.dates[source],
                    "label": label,
                    "basis": basis,
                    "evidence": exact,
                    "hits": hits,
                }
            )
        labels = [item["label"] for item in report["versions"]]
        report["verdict"] = decide(labels[-1], labels[:-1])
        if target is not None and not report["versions"][-1]["evidence"]:
            report["warnings"].append(
                "No comparable field in the active version. Check for other wording."
            )
        if any(item["basis"].startswith("NLI") for item in report["versions"]):
            report["warnings"].append(
                "NLI labels are model predictions. Inspect the retrieved text."
            )
        return report


def model_engine(chunks, dates):
    """Load on demand. Rules-only sessions do not import PyTorch or download models."""
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    return PolicyEngine(chunks, dates, encoder, load_nli())
