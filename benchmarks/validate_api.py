"""Replay the ten follow-up claims via the running dashboard API. No history writes."""

import httpx

CASES = [
    ("F01", "2025-12-15", "Interns receive a monthly stipend of INR 25,000.", "Contradicted"),
    ("F02", "2026-07-01", "The internship lasts 8 months.", "Contradicted"),
    ("F03", "2026-04-01", "The internship runs for 6 months.", "Supported"),
    ("F04", "2026-01-01", "Interns receive transportation allowances.", "Insufficient evidence"),
    ("F05", "2027-01-01", "The monthly stipend is INR 20,000.", "Outdated"),
    ("F06", "2026-03-01", "Interns submit a project report during their final week.", "Supported"),
    ("F07", "2025-08-01", "The internships lasts 10 months.", "Contradicted"),
    ("F08", "2024-05-01", "Interns receive health insurance.", "Insufficient evidence"),
    ("F09", "2022-12-01", "The internship lasts six months.", "Insufficient evidence"),
    ("F10", "2026-08-01", "Interns receive INR 25,000 each month.", "Supported"),
]


def main():
    results = {}
    with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False, timeout=240) as api:
        health = api.get("/health").raise_for_status().json()
        if "selective" not in health.get("modes", []):
            raise SystemExit("Restart the updated dashboard server first.")
        for mode in ("selective", "hybrid"):
            batch = {}
            print("Running", mode, flush=True)
            for key, day, claim, expected in CASES:
                payload = dict(
                    claim=claim, as_of=day, mode=mode, normalize=True, k=1, save_history=False
                )
                response = api.post("/verify?collection=0", json=payload)
                if response.is_error:
                    raise SystemExit(f"{key} returned HTTP {response.status_code} {response.text}")
                answer = response.json()
                report = answer["report"]
                if answer["id"] is not None or report["mode"] != mode or report["claim"] != claim:
                    raise SystemExit("Unexpected response. Check the server and API version.")
                batch[key] = report
                print(
                    key,
                    report["route"],
                    report["verdict"],
                    "OK" if report["verdict"] == expected else f"expected {expected}",
                )
            correct = sum(batch[key]["verdict"] == expected for key, _, _, expected in CASES)
            count = sum(row["nli_pairs"] for row in batch.values())
            print(f"{mode}  {correct}/{len(CASES)} correct  |  {count} NLI pairs")
            results[mode] = batch
    for field in ("verdict", "warnings"):
        changed = [
            key
            for key in results["hybrid"]
            if results["hybrid"][key][field] != results["selective"][key][field]
        ]
        print("Cases with different", field, changed)


if __name__ == "__main__":
    try:
        main()
    except httpx.RequestError as error:
        raise SystemExit(f"Check the local server and retry. {error}") from error
