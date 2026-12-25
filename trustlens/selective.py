"""Route one request. Keep the chosen mode and the path actually taken separate."""

import re
from typing import Callable


def normalize_duration(claim):
    """Experimental, opt-in handling of two whole-sentence duration forms."""
    match = re.fullmatch(
        r"(?:the )?internships? (?:lasts|last|runs for) "
        r"([1-9]\d?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve) months?\.?",
        " ".join(claim.split()),
        re.I,
    )
    if match:
        return f"The internship lasts {match[1].lower()} months."
    return claim


def verify_claim(request, rules, run_hybrid: Callable):
    """Defer model construction until the selected path actually needs it."""
    original = request.claim
    day = request.as_of.isoformat()
    mode = request.mode
    normalize = request.normalize if request.normalize is not None else mode == "selective"
    text = normalize_duration(original) if normalize else original

    # A valid collection has at least one edition. None may be eligible yet.
    eligible = any(d <= day for d in rules.dates.values())
    if not eligible:
        report = rules.check(text, day, request.k)
        route = "no_eligible_policy"
    elif mode == "hybrid":
        report = run_hybrid(text, day, request.k)
        route = "hybrid"
    else:
        report = rules.check(text, day, request.k)
        route = "rules"
        if mode == "selective" and report["verdict"] == "Insufficient evidence":
            report = run_hybrid(text, day, request.k)
            route = "rules_then_hybrid"

    report.update(
        claim=original,
        checked_claim=text,
        normalize=normalize,
        mode=mode,
        route=route,
        nli_pairs=sum(len(v["hits"]) for v in report["versions"]),
    )
    return report
