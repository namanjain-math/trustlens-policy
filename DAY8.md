# Day 8 · From a citation to its source

Start with the two fictional PDFs. Each has exactly two pages, with the stipend and duration on page 1 and mentoring on page 2. A third page in the conflict exercise exists only in the simulated report.

## 1. Run the visitor app on Windows

Open a terminal in the folder containing `streamlit_app.py`. Use Python 3.12 or 3.13. The launcher `py` can show installed versions with `py -0p`. Use `py -3.12` instead of `py -3.13` if that is the version installed.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -q
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit, normally http://127.0.0.1:8501. If the old dashboard occupies this port, stop that launcher with Ctrl+C or add `--server.port 8502`. The visitor app needs no FastAPI server or generated sample folder. Stop it with Ctrl+C.

## 2. Give an interviewer a two-minute demo

1. Open `docs/index.html` directly. Select the ₹20,000 claim. Click each edition or the page link beneath a quote. Compare the two printed amounts. The buttons also work on GitHub Pages once the update is published.
2. In the Streamlit app select **Upload PDFs**. Choose `docs/policies/policy_2024.pdf` and `docs/policies/policy_2026.pdf`. Assign **1 Jan 2024** and **1 Jan 2026** respectively. Each new edition replaces the older one for the same group.
3. Keep the default claim. Confirm each date by pressing Tab or clicking outside the field, then press **Verify claim**. Check the cited evidence.

| Check as of | Expected verdict | Reason |
| --- | --- | --- |
| 31 Dec 2023 | Insufficient evidence | Neither edition was in force |
| 31 Dec 2025 | Supported | The 2024 edition says INR 20,000 |
| 1 Jan 2026 | Outdated | The new policy says INR 25,000 and the old one supported INR 20,000 |

4. Keep the 2026 date and check “The monthly stipend is INR 35,000.” Expect **Contradicted**. Check “The internship lasts 6 months.” Expect **Supported**. Try a question about free housing. Rules should abstain.
5. In **Fictional samples**, expand **View cited page** to see the actual page. In upload mode, compare the quoted passage and page number against your own copy. Clear the session when finished.

## 3. What runs where

| Version | What it does |
| --- | --- |
| GitHub Pages, `docs/index.html` | 18 precomputed examples, benchmark chart and clickable PDF sources |
| Visitor app, `streamlit_app.py` | Uses the Python engine directly for new claims and one or two PDFs. Keeps the latest report in session state. |
| Local app, `python -m trustlens` | The original dashboard, API, saved library, SQLite history and analytics. Run `python -m trustlens.demo` first. Keep these services local. |

The visitor app starts in **Rules** mode. It recognises a limited set of monthly INR and duration statements. Scans, exceptions and unfamiliar wording can give incomplete results. Changing the check date does not change the effective date of a document.

### Optional model trial on your own computer

Stop the app first. Install the extra packages once. Restarting with this PowerShell environment variable enables Hybrid and Selective. The first model run downloads pretrained weights unless cached. Test memory use and latency before considering public model hosting.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-models.txt
$env:TRUSTLENS_MODELS = "1"
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

To return to Rules only, stop the app, run `Remove-Item Env:TRUSTLENS_MODELS` in that terminal and restart. The old benchmark numbers refer to the original evaluation cases only.

## 4. Publish the update yourself

The separate patch included next to the project targets the cleaned public repository. Never apply it to the private development repository. From the extracted parent directory containing `day8.patch`, use a new destination folder.

```powershell
git clone https://github.com/namanjain-math/trustlens-policy.git public-day8
Set-Location public-day8
git remote -v
git apply --check ..\day8.patch
```

Confirm that the remote is **namanjain-math/trustlens-policy**. A successful check usually prints nothing. If it reports any errors, pause to compare the files before applying. The downloaded snapshot may differ from the latest public version.

```powershell
git apply --index ..\day8.patch
git --no-pager diff --cached --stat
git status
..\trustlens-policy\.venv\Scripts\python.exe -m unittest discover -q
```

Expect only the two fictional PDFs, the public demo, the visitor app, its tests, documentation, requirements and configuration. Check that no private uploads, databases or secrets are staged. When happy with the changes and passing tests, publish the update.

```powershell
git commit -m "Link sample PDF citations and add a session-based Streamlit verifier"
git push origin main
```

Open [GitHub Pages](https://namanjain-math.github.io/trustlens-policy/) after the site rebuilds. Verify both links and the benchmark tab. The button points to local setup instructions until you have a real hosted URL.

## 5. Host the visitor app

1. Use your own browser to sign in at [Streamlit Community Cloud](https://share.streamlit.io/). Review its GitHub permissions and choose the public repository. Keep private projects separate.
2. Choose **Create app** and the GitHub deployment option. Select `namanjain-math/trustlens-policy`, branch `main`, file `streamlit_app.py`. Choose Python 3.12 in Advanced settings. Use the root requirements.txt and leave the model flag unset for this first deployment.
3. Deploy, then test the actual URL in a private window. Try both the sample and a non-confidential upload. Check a second browser session and confirm it starts with no report. If sign-in is required, review sharing before distributing the URL.
4. Once the app works, find `id="open-app"` in `docs/index.html`. Replace that anchor's href with your verified HTTPS app URL, and change the visible words to **Upload your own PDFs**. Add the same URL to the README alongside the interactive demo. Commit those two edits. Keep your existing résumé demo link so visitors can start with the quick walkthrough.
5. Confirm both the demo and the new button from a signed-out browser. The hosted visitor app runs Rules by default. Do not advertise live NLI unless tested on the host.

[Streamlit deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)

## Privacy and operating limits

Use public or fictional documents only. Uploads go to the Streamlit host. The app writes no uploaded policies or reports to the project database. Each session has its own widgets and last report. The optional shared model cache holds model weights and a lock only. A reset clears the visible inputs and result. It makes no guarantee about immediate removal from server memory, logs or backups.

The visitor app limits each of two text PDFs to 3 MB and 20 pages. It rejects unreadable pages, duplicate dates, duplicate filenames and oversized text. PDF extraction uses a separate child process with a timeout and extra Linux resource limits. Those controls do not provide a security sandbox. Restrict public use to demo data. Before accepting confidential documents or heavy traffic, review hosting, access controls, parser isolation, dependencies, retention, and rate limits. Keep the version with shared SQLite storage on your own computer.
