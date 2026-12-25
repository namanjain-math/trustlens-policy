"""Run with Streamlit. All verification and persistence go through FastAPI."""

import json
import re
from collections import Counter
from datetime import date
from html import escape
from pathlib import Path

import httpx
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="TrustLens • Policy checks", page_icon="🔎", layout="wide")
st.html(Path(__file__).with_name("lens.css"))
state = st.session_state
BASE = "http://127.0.0.1:8000"
DEMO = "Interns receive a monthly stipend of INR 20,000."
COLORS = {
    "Supported": "#087565",
    "Outdated": "#b9660c",
    "Contradicted": "#b4374f",
    "Insufficient evidence": "#616b83",
    "Review required": "#754cb4",
}
NAV = {
    "Verify": "fact_check",
    "Library": "library_books",
    "History": "history",
    "Analytics": "bar_chart",
}


def api(method, route, **kwargs):
    try:
        response = httpx.request(method, BASE + route, timeout=240, trust_env=False, **kwargs)
        if response.is_error:
            try:
                error = response.json()["detail"]
                if isinstance(error, list):
                    error = " ".join(f"{e['loc'][-1]} — {e['msg']}" for e in error)
            except (KeyError, TypeError, ValueError):
                error = "Check your API terminal and try again."
            st.error(f"Request {response.status_code}")
            st.text(str(error))
            st.stop()
        return response.json()
    except (httpx.HTTPError, ValueError):
        st.error("The local API did not respond. Check the first terminal, then reconnect.")
        st.code(
            r".\.venv\Scripts\python.exe -m uvicorn trustlens.api:app --host 127.0.0.1 --port 8000"
        )
        if st.button("Reconnect"):
            st.rerun()
        st.stop()


def page_title(eyebrow, title, intro):
    st.html(
        f'<div class="overline">{eyebrow}</div><h1>{title}</h1><div class="intro">{intro}</div>'
    )


def go_to(page):
    state.page = page


def sub(text):
    st.html(f'<div class="section-title">{escape(text)}</div>')


def label(text, tone="#40566d"):
    return f'<span class="tag" style="color:{tone};background:{tone}12">{escape(text)}</span>'


def quote(text):
    safe = escape(text)
    return re.sub(
        r"((?:INR\s*|₹\s*|Rs\.?\s*)[\d,]+|\b(?:six|\d+) months?\b)",
        r"<mark>\1</mark>",
        safe,
        flags=re.I,
    )


def fig_style(fig, height=235):
    fig.update_layout(
        height=height,
        margin=dict(t=10, b=25, l=110, r=25),
        font=dict(family="Arial", size=13, color="#37485c"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(
        fig, key=fig.layout.meta, theme=None, width="stretch", config={"displayModeBar": False}
    )


def show_report(report, record_id=None):
    verdict = report["verdict"]
    accent = COLORS.get(verdict, "#40566d")
    source = report["active_source"] or "No eligible edition"
    saved = f"Saved #{record_id}" if record_id else "Unsaved"
    st.html(f"""<div class="verdict" style="border-left-color:{accent}">
    <div class="meta">PROVISIONAL VERDICT &nbsp; / &nbsp; {report["mode"].upper()}</div>
    <div class="big" style="color:{accent}">{escape(verdict)}</div>
    <div class="claim">{escape(report["claim"])}</div>
    <div class="detail">{escape(source)} &nbsp; · &nbsp; {escape(report["as_of"])} &nbsp; · &nbsp; {saved}</div></div>""")
    route = report.get("route")
    if route:
        path = {
            "rules": "Rules only",
            "hybrid": "Full Hybrid",
            "rules_then_hybrid": "Rules → Hybrid",
            "no_eligible_policy": "No eligible policy",
        }
        st.caption(f"{path.get(route, route)} · {report['nli_pairs']} NLI pairs")
        if report.get("checked_claim") != report["claim"]:
            st.text("Checked wording · " + report["checked_claim"])
        if report["mode"] == "selective" and route == "rules":
            st.info("NLI skipped. Select Hybrid to check for model disagreements.")
    for warning in report["warnings"]:
        st.html(f'<div class="notice">{escape(warning)}</div>')
    if report["versions"]:
        sub("Evidence by edition")
    for vi, version in enumerate(reversed(report["versions"])):
        name = version["source"]
        active = name == report["active_source"]
        flag = {
            "entailment": "Supports",
            "contradiction": "Conflicts",
            "neutral": "Unresolved",
            "review": "Review",
        }[version["label"]]
        tone = {"Supports": "#087565", "Conflicts": "#ad3851"}.get(flag, "#5b637a")
        place = "Active" if active else "Earlier"
        card = f"""<div class="evidence"><div class="row"><b>{escape(name)}</b>
        {label(flag, tone)}</div><div class="detail">{place} from {version["effective"]} · {escape(version["basis"])}</div>"""
        for item in version["evidence"]:
            card += f"""<div class="excerpt">{quote(item["quote"])}</div>
            <div class="detail">Page {item["page"]} · Chunk {item["chunk_on_page"]}</div>"""
        if not version["evidence"] and not version["hits"]:
            card += '<div class="detail">No matching rule in this edition.</div>'
        st.html(card + "</div>")
        for hi, hit in enumerate(version["hits"]):
            with st.expander(
                f"Page {hit['page']} · Chunk {hit['chunk_on_page']} · Cosine {hit['cosine']:.3f} · NLI {hit['prediction']}",
                expanded=not bool(version["evidence"]),
            ):
                st.html(f'<div class="excerpt">{quote(hit["quote"])}</div>')
                scores = hit["scores"]
                if scores:
                    bar = go.Figure(
                        go.Bar(
                            x=list(scores.values()),
                            y=list(scores),
                            orientation="h",
                            text=[f"{s:.1%}" for s in scores.values()],
                            textposition="auto",
                            marker_color=[
                                {
                                    "neutral": "#78869e",
                                    "entailment": "#088572",
                                    "contradiction": "#bf5266",
                                }[x]
                                for x in scores
                            ],
                            hovertemplate="%{y} %{x:.2%}<extra></extra>",
                        )
                    )
                    bar.update_xaxes(range=[0, 1], tickformat=".0%", gridcolor="#edf0f5")
                    # Different passages may receive identical scores. Keep the charts distinct.
                    bar.update_layout(meta=f"nli-{vi}-{hi}")
                    bar.update_yaxes(automargin=True)
                    fig_style(bar, 155)
                    st.caption(
                        "Model scores describe this passage–claim pair. Check the wording before relying on a prediction."
                    )
    st.download_button(
        "Download report",
        json.dumps(report, ensure_ascii=False, indent=2),
        "trustlens-report.json",
        "application/json",
        icon=":material/download:",
    )


def verify_page(sets):
    page_title(
        "01  /  Verification",
        "Check a claim",
        "Compare a statement with the policy in force on a chosen date.",
    )
    if not sets:
        st.info("Add a policy in Library to get started.")
        st.button("Open Library", on_click=go_to, args=("Library",))
        return
    options = {c["id"]: c for c in sets}
    if state.get("selected") not in options:
        state.selected = next(iter(options))
    left, right = st.columns([0.91, 1.09], gap="large")
    with left:
        with st.container(border=True):
            sub("Verification settings")
            chosen = st.selectbox(
                "Policy set",
                list(options),
                index=list(options).index(state.selected),
                format_func=lambda i: options[i]["title"] + (f"  ·  #{i}" if i else ""),
            )
            state.selected = chosen
            docs = options[chosen]["documents"]
            st.caption(f"{len(docs)} edition(s)   ·   {sum(d['chunks'] for d in docs)} passages")
            text = st.text_area(
                "Claim",
                DEMO if not chosen else "",
                key=f"claim_{chosen}",
                height=104,
                max_chars=500,
                placeholder="Enter one statement to check",
            )
            day = st.date_input(
                "Check as of",
                value=date.fromisoformat(docs[-1]["effective"]),
                format="DD/MM/YYYY",
                min_value=date(1900, 1, 1),
                max_value=date(2100, 12, 31),
                key=f"when_{chosen}",
            )
            mode = st.radio(
                "Verification mode",
                ["Rules", "Hybrid", "Selective"],
                horizontal=True,
                index=0 if chosen == 0 else 1,
                key=f"mode_{chosen}",
            )
            if mode == "Rules":
                st.caption("Quick check for exact monthly INR stipends and internship durations.")
                k = 1
            else:
                if mode == "Selective":
                    st.caption(
                        "Run the models only if the rules find insufficient evidence in an eligible policy."
                    )
                else:
                    st.caption(
                        "Check eligible passages with NLI even when a rule resolves the claim."
                    )
                k = st.slider("Passages per edition", 1, 10, 1)
            normalize = st.checkbox(
                "Normalise internship duration wording",
                value=(mode == "Selective"),
                key=f"normalize_{chosen}_{mode}",
                help="Recognise variants such as ‘The internship runs for six months.’ Keep the original claim in the report.",
            )
            keep = st.checkbox("Save this check to history", value=False)
            if keep:
                st.caption("The saved report includes the claim and cited text.")
            if st.button(
                "Verify claim",
                type="primary",
                icon=":material/search:",
                width="stretch",
                disabled=not text.strip() or day is None,
            ):
                payload = {
                    "claim": text,
                    "as_of": day.isoformat(),
                    "mode": mode.lower(),
                    "k": k,
                    "save_history": keep,
                    "normalize": normalize,
                }
                with st.spinner("Checking the eligible editions…"):
                    state.answer = api("POST", f"/verify?collection={chosen}", json=payload)
        st.caption(
            "Each newer edition is assumed to fully replace the previous policy for the same group."
        )
    with right:
        if "answer" not in state and chosen == 0:
            state.answer = api(
                "POST",
                "/verify",
                json={
                    "claim": DEMO,
                    "as_of": docs[-1]["effective"],
                    "mode": "rules",
                    "k": 1,
                    "save_history": False,
                },
            )
        reply = state.get("answer")
        r = reply["report"] if reply else {}
        if (
            r.get("collection", {}).get("id") == chosen
            and r.get("claim") == text.strip()
            and day
            and r.get("normalize", False) == normalize
            and r.get("as_of") == day.isoformat()
            and r.get("mode") == mode.lower()
            and r.get("k_per_version") == k
        ):
            show_report(r, reply["id"])
        else:
            sub("Eligible editions")
            for d in reversed(docs):
                eligible = day and d["effective"] <= day.isoformat()
                st.html(
                    f'<div class="evidence"><div class="row"><b>{escape(d["source"])}</b>{label("Eligible" if eligible else "Future")}</div><div class="detail">Effective {d["effective"]}</div></div>'
                )
            st.info("Select Verify claim to get a fresh result.")


def library_page(sets):
    page_title(
        "02  /  Documents",
        "Policy library",
        "Group editions of one policy together. Keep unrelated policies in separate sets.",
    )
    left, right = st.columns([1, 1], gap="large")
    with left:
        with st.container(border=True):
            sub("Add a policy set")
            name = st.text_input("Set name", max_chars=70, placeholder="e.g. Internship handbook")
            uploads = st.file_uploader(
                "Choose 1–8 text PDFs",
                type=["pdf"],
                accept_multiple_files=True,
                key=f"pdfs{state.get('revision', 0)}",
            )
            st.caption("Up to 10 MB and 100 pages each. Assign distinct dates below.")
            days = []
            for idx, file in enumerate(uploads):
                st.text(file.name)
                day = st.date_input(
                    f"Effective date · edition {idx + 1}",
                    value=None,
                    format="DD/MM/YYYY",
                    min_value=date(1900, 1, 1),
                    max_value=date(2100, 12, 31),
                    key=f"date_{idx}_{file.file_id}",
                )
                if day:
                    days.append(day.isoformat())
            st.caption(
                "Extracted passages and dates are saved locally. Original PDF files are not kept in the database."
            )
            if st.button(
                "Add to library",
                type="primary",
                width="stretch",
                icon=":material/add:",
                disabled=not (
                    name.strip() and 0 < len(uploads) <= 8 and len(days) == len(uploads)
                ),
            ):
                files = [("files", (f.name, f.getvalue(), "application/pdf")) for f in uploads]
                with st.spinner("Reading text and recording page references…"):
                    data = api(
                        "POST",
                        "/collections",
                        files=files,
                        data={"title": name, "dates": json.dumps(days)},
                    )
                state.selected = data["id"]
                state.revision = state.get("revision", 0) + 1
                state.page = "Verify"
                state.pop("answer", None)
                st.rerun()
    with right:
        sub("Available sets")
        for c in sets:
            key = c["id"]
            with st.container(border=True):
                st.html(
                    f'<div class="row"><b>{escape(c["title"])}</b>{label("Demo" if key == 0 else f"#{key}")}</div>'
                )
                for d in c["documents"]:
                    st.html(
                        f'<div class="filename">{escape(d["source"])}</div><div class="detail">{d["effective"]} · {d["pages"]} pages · {d["chunks"]} passages</div>'
                    )
                    if d["skipped"]:
                        st.warning(f"No selectable text on pages {d['skipped']}.")
                if st.button("Use this set", key=f"use{key}", width="stretch"):
                    state.selected = key
                    state.page = "Verify"
                    state.pop("answer", None)
                    st.rerun()
                if key:
                    with st.expander("Remove set"):
                        ok = st.checkbox(
                            "Remove extracted passages. Saved reports will remain.", key=f"ok{key}"
                        )
                        if st.button("Confirm removal", key=f"delete{key}", disabled=not ok):
                            api("DELETE", f"/collections/{key}")
                            state.pop("answer", None)
                            st.rerun()


def history_page():
    page_title(
        "03  /  Saved reports",
        "History",
        "Reopen the evidence captured at the time of each check.",
    )
    rows = api("GET", "/activity")
    if not rows:
        st.info("Tick Save this check to history when verifying your next claim.")
        return
    a, b = st.columns([0.88, 1.12], gap="large")
    with a:
        term = st.text_input("Search saved claims", placeholder="Search by text")
        filt = st.selectbox("Verdict", ["All verdicts"] + sorted({r["verdict"] for r in rows}))
        match = {
            r["id"]: r
            for r in rows
            if (filt == "All verdicts" or r["verdict"] == filt)
            and term.casefold() in r["claim"].casefold()
        }
        if not match:
            st.info("No matching checks.")
            return
        rid = st.selectbox(
            "Saved check",
            list(match),
            format_func=lambda i: f"#{i} · {match[i]['verdict']} · {match[i]['claim'][:46]}",
        )
        entry = match[rid]
        st.text(entry["collection"])
        st.caption(f"Saved {entry['saved_utc']} UTC")
    with b:
        show_report(api("GET", f"/history/{rid}"), rid)


def analytics_page():
    page_title(
        "04  /  Activity",
        "Analytics",
        "Counts describe saved checks, including repeat runs. They do not measure model accuracy.",
    )
    rows = api("GET", "/activity")
    if not rows:
        st.info("Save at least one report to see the charts.")
        return
    mode = st.radio("Filter by mode", ["All", "Rules", "Hybrid", "Selective"], horizontal=True)
    rows = [r for r in rows if mode == "All" or r["mode"] == mode.lower()]
    if not rows:
        st.info("No saved checks for this mode.")
        return
    counts = Counter(r["verdict"] for r in rows)
    unique = len({r["claim"].casefold().strip() for r in rows})
    repeated = len(rows) - unique
    warnings = sum(1 for r in rows if r["warnings"] > 0)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Saved checks", len(rows), border=True)
    col2.metric("Distinct claim texts", unique, border=True)
    col3.metric("Checks with warnings", warnings, border=True)
    col4.metric("Repeated checks", repeated, border=True)
    a, b = st.columns(2)
    with a, st.container(border=True):
        sub("Verdict distribution")
        pie = go.Pie(
            labels=list(counts),
            values=list(counts.values()),
            hole=0.68,
            marker={"colors": [COLORS[x] for x in counts]},
            textinfo="value",
            sort=False,
        )
        fig = go.Figure(pie)
        fig.update_layout(
            legend=dict(orientation="h", y=-0.08),
            annotations=[dict(text=str(len(rows)), showarrow=False, font_size=24)],
        )
        fig_style(fig, 310)
    with b, st.container(border=True):
        sub("Checks per day · UTC")
        days = Counter(r["saved_utc"][:10] for r in rows)
        fig = go.Figure(
            go.Bar(
                x=sorted(days),
                y=[days[d] for d in sorted(days)],
                marker_color="#108472",
                text=[days[d] for d in sorted(days)],
                textposition="auto",
            )
        )
        fig.update_xaxes(type="category")
        fig.update_yaxes(
            tickformat="d",
            dtick=max(1, max(days.values()) // 5),
            rangemode="tozero",
            gridcolor="#e4eae9",
        )
        fig_style(fig, 310)
    sub("Saved checks")
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        column_order=[
            "id",
            "verdict",
            "claim",
            "mode",
            "route",
            "nli_pairs",
            "warnings",
            "as_of",
            "saved_utc",
            "elapsed_ms",
        ],
    )


state.setdefault("page", "Verify")
with st.sidebar:
    st.html("""<div class="brand">TrustLens</div>
    <div class="menu-title">WORKSPACE</div>""")
    for name, icon in NAV.items():
        st.button(
            name,
            icon=f":material/{icon}:",
            key=f"nav{name}",
            on_click=go_to,
            args=(name,),
            type="primary" if state.page == name else "secondary",
            width="stretch",
        )
    st.divider()
    status = api("GET", "/health")
    if "selective" not in status.get("modes", []):
        st.warning("Restart the server with python -m trustlens to load the Selective update.")
        st.stop()
    st.html('<div class="connection">● &nbsp; Local API connected</div>')
    st.caption("TrustLens 0.5 · Local workspace")
    st.link_button("API documentation", BASE + "/docs", icon=":material/open_in_new:")
if state.page == "Verify":
    verify_page(api("GET", "/collections"))
elif state.page == "Library":
    library_page(api("GET", "/collections"))
elif state.page == "History":
    history_page()
else:
    analytics_page()
