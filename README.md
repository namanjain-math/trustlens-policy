# TrustLens

**Was the ₹20,000 stipend ever correct?** TrustLens checks a claim against the policy in force on a chosen date. Each result shows the edition, page and quote behind the decision.

[Live AI Application](https://trustlens-policy-ai.streamlit.app/) | [Rules-only application](https://trustlens-policy.streamlit.app/)

Upload public or fictional PDFs and compare Rules, Selective and Hybrid. The first AI check may take a few seconds while the models load.

[Interactive walkthrough](https://namanjain-math.github.io/trustlens-policy/) · [Follow the Python walkthrough](notebooks/policy_changes.ipynb) · [Inspect the evaluation cases](benchmarks/claims.csv)

| Same claim, different date | Active edition | Evidence | Verdict |
| --- | --- | --- | --- |
| 31 Dec 2023 | None | Neither edition had taken effect | Insufficient evidence |
| 31 Dec 2025 | 2024 | Page 1 gives INR 20,000 per month | Supported |
| 1 Jan 2026 | 2026 | Page 1 gives INR 25,000 per month | Outdated |

The demo uses two fictional internship policies. Each edition fully replaces the preceding one for the same group. At ₹35,000 the verdict becomes **Contradicted**, because no eligible edition ever supported that amount. Two incompatible values in the active edition can trigger **Review required**.

[Open the 2024 PDF](docs/policies/policy_2024.pdf) · [Open the 2026 PDF](docs/policies/policy_2026.pdf)

Both PDFs have two pages. Page 1 covers pay and duration. Page 2 covers mentoring and assessment. The conflict example adds a simulated third page in memory. It is absent from both source files.

## Try your own PDFs

The [Streamlit upload app](streamlit_app.py) runs the Python verifier directly. From the root of the repository, after installing the dependencies below, run `python -m streamlit run streamlit_app.py` with your virtual environment active. It needs no separate API or database. Use **Upload PDFs**, choose one or two text PDFs and enter a distinct effective date for each. Try the sample PDFs above with 1 January 2024 and 1 January 2026.

The app handles uploaded documents on the server. Use only public or fictional data. Reports stay in the current Streamlit session. Rules cover exact monthly INR stipends and internship durations. See [the deployment guide](DAY8.md) for optional model setup, limits and a test checklist.

## Try it locally

The browser demo switches among 18 precomputed examples. You can also open `docs/index.html` directly. For new PDFs, custom claims, history and model inference, run the Python app from the repository root.

Use Python 3.12 or 3.13. In Windows PowerShell run the following commands.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m trustlens.demo
.\.venv\Scripts\python.exe -m trustlens
```

On macOS or Linux, use `python3 -m venv .venv` and replace the Python executable in the remaining commands with `.venv/bin/python`. The sample generator recreates the fictional PDFs and four passages in `output/`.

Open the [dashboard](http://127.0.0.1:8501) or [API explorer](http://127.0.0.1:8000/docs). Choose **Rules** and try the three dates above. Press Ctrl+C in the launcher terminal to stop both services.

The following commands assume the virtual environment is active. You can also substitute its full Python executable as above.

- **Hybrid and Selective** require `python -m pip install -r requirements-models.txt`. The first model run needs internet access or cached weights. Models load on CPU when needed.
- **Notebook** users can install `ipykernel` in the same environment, then select it in their editor.
- **Offline tests** run with `python -m unittest discover -q`. The tests use model doubles and temporary data. Passing the suite checks software behaviour separately from model accuracy.

## How a verdict is reached

```mermaid
flowchart TD
    A["Text PDFs with effective dates"] --> B["Extract passages and page references"]
    B --> C["Choose eligible editions"]
    D["Claim and check date"] --> C
    C -->|None| E["Insufficient evidence"]
    C -->|Eligible| F["Compare each edition with the claim"]
    F --> G["Resolve active and earlier evidence"]
    G --> H["Verdict, citations and warnings"]
    E --> H
    H -->|Save requested| I["Local SQLite history"]
```

**Rules** compares explicit, monthly INR stipends and internship durations. Optional duration normalisation recognises a small set of paraphrases and preserves qualifications such as “up to” and “never”.

**Hybrid** retrieves passages using cosine similarity with `sentence-transformers/all-MiniLM-L6-v2`. It scores each passage–claim pair using `typeform/distilbert-base-uncased-mnli` for natural language inference (NLI). Comparable numerical fields take priority. The model once treated ₹25,000 as supporting a ₹20,000 claim, so disagreement on a cited passage produces a warning.

**Selective** runs Rules first and calls Hybrid when evidence is insufficient and an edition is eligible. A rule conflict goes straight to review. Skipping NLI also removes the opportunity to detect model disagreement.

## Reproduce the comparison

After generating the sample, run either of the following from the root. No dashboard server is needed.

```sh
python -m benchmarks.compare
python -m benchmarks.compare --models
```

The first command runs both Rules configurations. The second requires the model dependencies and runs all five strategies. Each exports a timestamped JSON report under `output/`.

![On 24 cases, Rules got 16 correct, normalised Rules and Hybrid each got 19, and normalised Hybrid and Selective each got 20.](docs/benchmark.svg)

The recorded evaluation used 12 separate development examples and 24 labelled evaluation cases, with one retrieved passage per eligible edition. Two cases add a synthetic conflicting page in memory. Each case ran three times after warm-up. Pair counts cover one pass. Package versions and model revisions can affect results.

- **Quality.** Normalised Rules led on macro F1 (0.832). Normalised Hybrid and Selective each got 20/24 right (83.33%). All 24 predictions matched, including four errors.
- **Work saved.** Selective reduced NLI pairs from 39 to 16 (58.97%). Four warning lists changed (T01, T08, T22, T23). Pair count alone cannot establish a speedup.
- **Failure cases.** Two unfamiliar pay phrases and a paid-leave claim went to review. T20 was incorrectly contradicted, even though the policy did not address working from home.
- **Follow-up.** With the full API running, use `python -m benchmarks.validate_api` in a second terminal. Both normalised approaches got 10/10 on these additional claims, with 15 versus 5 pairs. They share the same policy family and include no reference case for Review required.

## Project map

| Directory | Purpose |
| --- | --- |
| [trustlens](trustlens/) | PDF extraction, verification, local API, Streamlit dashboard and SQLite storage |
| [benchmarks](benchmarks/) | Labelled claims, metrics, strategy comparison and API replay |
| [tests](tests/) | Offline regression tests including a check of every static scenario against the Rules engine |
| [notebooks](notebooks/) | A runnable, output-free introduction to the date boundary and evaluation |
| [docs](docs/) | Static GitHub Pages walkthrough and benchmark figure |

## Limits and data handling

This is a local, single-user prototype. Keep both services on loopback. Uploaded policy text and saved reports live in `output/checks.sqlite3`. Removing a policy set preserves earlier report snapshots. The static demo uses fictional examples only and has no upload endpoint.

Image-only PDFs need OCR. Page breaks, unfamiliar wording, exceptions and partial amendments may lead to missed evidence. Review the cited text. The small benchmark does not establish accuracy on unrelated policies.
