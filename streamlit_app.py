"""Single-process Streamlit entry point for visitors. Run from the project root."""

import os
from datetime import date
from threading import Lock

import streamlit as st

from trustlens.visitor import DATES, SAMPLES, check, examples, read_uploads

st.set_page_config(page_title="TrustLens · Check a policy", page_icon="📄", layout="wide")
MODELS = os.getenv("TRUSTLENS_MODELS") == "1"
START = date(2026, 1, 1)
DEFAULT = "Interns receive a monthly stipend of INR 20,000."


@st.cache_resource
def shared_models():
    # Only the model weights and a lock are shared. Each check builds a fresh document index.
    from sentence_transformers import SentenceTransformer
    from trustlens.nli import load_nli

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu"), load_nli(), Lock()


prefix = "input_" + str(st.session_state.get("generation", 0)) + "_"


def clear_report():
    st.session_state.pop("last_check", None)


def new_file(i):
    clear_report()
    st.session_state.pop(prefix + f"effective{i}", None)


def reset():
    clear_report()
    st.session_state.generation = st.session_state.get("generation", 0) + 1


def show(report, sample):
    st.caption("PROVISIONAL VERDICT")
    tone = {"Supported": "green", "Outdated": "orange", "Contradicted": "red",
            "Review required": "violet"}.get(report["verdict"], "grey")
    st.subheader(f":{tone}[{report['verdict']}]")
    st.text(report["claim"])
    st.caption(f"As of {report['as_of']} · {report['mode'].title()} · {report['nli_pairs']} NLI pairs")
    if report["checked_claim"] != report["claim"]:
        st.text("Normalised claim · " + report["checked_claim"])
    for warning in report["warnings"]:
        st.text("Review note · " + warning)
    for i, version in enumerate(reversed(report["versions"])):
        with st.container(border=True):
            st.caption(("ACTIVE" if i == 0 else "EARLIER") + "  /  " + version["effective"])
            st.text(version["source"])
            st.write(version["label"].title() + " · " + version["basis"])
            for entry in version["evidence"]:
                st.text("“" + entry["quote"] + "”")
                st.caption(f"Page {entry['page']} · Passage {entry['chunk_on_page']}")
                if sample:
                    with st.expander("View cited page"):
                        import pymupdf
                        from trustlens.library import PDF_LOCK

                        # Only render the two bundled fixtures. Visitors' PDFs stay in the child parser.
                        with PDF_LOCK, pymupdf.open(SAMPLES / version["source"]) as pdf:
                            page = pdf[entry["page"] - 1]
                            image = page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")
                        st.image(image, width="stretch")
            for hit in version["hits"]:
                with st.expander(f"Page {hit['page']} · Cosine {hit['cosine']:.3f} · NLI {hit['prediction']}"):
                    st.text(hit["quote"])
                    st.json(hit["scores"])
    with st.expander("Inspect report"):
        st.json(report)


st.caption("TRUSTLENS   /   INTERNSHIP POLICIES")
st.title("Check a claim")
st.write("Choose the date that matters. Each new edition replaces the previous one for the same group.")
left, right = st.columns([1, 1.12], gap="large")
with left:
    source = st.radio("Policy source", ["Fictional samples", "Upload PDFs"], horizontal=True,
                      on_change=clear_report, key=prefix + "source")
    sample = source == "Fictional samples"
    uploads = []
    if sample:
        cols = st.columns(2)
        for col, (name, effective) in zip(cols, DATES.items()):
            col.download_button("Download " + effective[:4] + " PDF", (SAMPLES / name).read_bytes(),
                                file_name=name, mime="application/pdf", on_click="ignore")
        st.caption("Both editions took effect on 1 January of their respective years.")
    else:
        st.warning("Use only fictional or public PDFs. Files go to the app server for processing. "
                   "This app does not save your uploads or reports to a database.")
        st.caption("One or two text PDFs of the same policy. Up to 3 MB and 20 pages each. No scans.")
        for i in range(2):
            file = st.file_uploader("First edition" if not i else "Second edition (optional)",
                                    type=["pdf"], key=prefix + f"file{i}", max_upload_size=3,
                                    on_change=new_file, args=(i,))
            if file:
                effective = st.date_input(f"Effective date for edition {i+1}", value=None,
                                          key=prefix + f"effective{i}", on_change=clear_report)
                uploads.append((file, effective))
    claim = st.text_area("Claim", DEFAULT, max_chars=500, height=90, key=prefix + "claim", on_change=clear_report)
    day = st.date_input("Check as of", value=START, key=prefix + "day", on_change=clear_report)
    mode = "rules"
    if MODELS:
        mode = st.radio("Mode", ["Rules", "Selective", "Hybrid"], horizontal=True,
                        on_change=clear_report, key=prefix + "mode").lower()
    st.caption("Rules check exact monthly INR stipends and internship durations. "
               "Try “The internship lasts 6 months.” Other wording can return insufficient evidence.")
    normalize = st.checkbox("Normalise duration wording", value=True, on_change=clear_report, key=prefix + "normalize")
    submit = st.button("Verify claim", type="primary", width="stretch")
    st.button("Clear this session", on_click=reset)
with right:
    if submit:
        clear_report()
        try:
            if not sample and (not uploads or any(eff is None for _, eff in uploads)):
                raise ValueError("Choose a PDF and set a date for each uploaded edition.")
            if not day or not claim.strip():
                raise ValueError("Enter a claim and check date.")
            with st.spinner("Reading the policies and checking the claim…"):
                files = examples() if sample else [(f.name, e.isoformat(), f.getvalue()) for f, e in uploads]
                bundle = read_uploads(files)
                st.session_state.last_check = check(bundle, claim, day, mode,
                                                    shared_models if MODELS else None, normalize)
        except ValueError as exc:
            st.text("Check the input · " + str(exc))
        except Exception:
            st.error("Unable to finish this check. Try Rules mode and a short text PDF.")
    if "last_check" in st.session_state:
        show(st.session_state.last_check, sample)
    elif not submit and not sample:
        with st.container(border=True):
            st.caption("YOUR DOCUMENTS")
            st.subheader("Compare editions")
            st.write("Enter the date each edition took effect. Set the date of your check, then select Verify claim.")
            st.write("Only editions already in force by that date can contribute evidence.")
    elif not submit:
        with st.container(border=True):
            st.caption("TRY A DATE CHANGE")
            st.subheader("Was ₹20,000 ever correct?")
            st.write("With the sample policies, verify the same claim twice. Compare the evidence on either side of the change.")
            st.markdown("**31 Dec 2025**  —  The 2024 policy pays ₹20,000 per month.")
            st.markdown("**1 Jan 2026**  —  The new policy raises the stipend to ₹25,000.")
            st.caption("The verdict and its citations will appear here.")
st.divider()
st.caption("Check the cited passages before relying on a result. This version has no shared library or saved history.")
