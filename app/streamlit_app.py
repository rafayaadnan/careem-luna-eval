"""Frontend: upload per-variant test runs, judge results and the dataset; browse stored files; run the evaluation."""
import streamlit as st

from luna_eval import compare, service
from luna_eval.db import VARIANTS, Database

st.set_page_config(page_title="Luna agent evaluation", layout="wide")


@st.cache_resource
def get_db():
    return Database()


db = get_db()
st.title("Careem Luna: agent variant evaluation")
st.caption("Real Luna exports stay on this machine (local SQLite file, git-ignored).")
tab_new, tab_db, tab_eval = st.tabs(["1. New submission", "2. Stored data", "3. Evaluate and results"])


def read(up):
    return (up.name, up.getvalue()) if up else None


with tab_new:
    st.subheader("Agent")
    name = st.text_input("Agent name", placeholder="e.g. Box: How to use app")
    desc = st.text_area("Short description", height=80)
    st.subheader("Golden dataset (one file for all three variants)")
    golden = st.file_uploader("Dataset (.csv / .xlsx)", type=["csv", "xlsx"], key="golden")
    st.subheader("Test runs and LLM-judge results, per variant")
    cols = st.columns(3)
    runs, judge = {}, {}
    for col, v in zip(cols, VARIANTS):
        with col:
            st.markdown(f"**{v}**")
            runs[v] = st.file_uploader("Test runs", type=["csv", "xlsx", "zip"], key=f"runs_{v}")
            judge[v] = st.file_uploader("LLM judge results (optional)", type=["csv", "xlsx", "zip"], key=f"judge_{v}")
    if st.button("Save submission", type="primary"):
        try:
            aid = service.submit(db, name, desc, read(golden), {v: read(f) for v, f in runs.items()},
                                 {v: read(f) for v, f in judge.items()})
            st.success(f"Saved agent '{name.strip()}' (id {aid}). Go to the Evaluate tab to score it.")
        except ValueError as e:
            st.error(str(e))

agents = db.list_agents()
labels = {a["id"]: f"{a['name']} (id {a['id']})" for a in agents}

with tab_db:
    if not agents:
        st.info("Nothing stored yet.")
    for a in agents:
        with st.expander(f"{a['name']}: {a['description'] or 'no description'}"):
            files = db.list_files(a["id"])
            st.dataframe([{"kind": f["kind"], "variant": f["variant"] or "all", "file": f["filename"],
                           "bytes": f["bytes"], "uploaded": f["uploaded_at"], "sha256": f["sha256"][:12]} for f in files],
                         use_container_width=True)
            if st.button("Delete this agent and all its data", key=f"del_{a['id']}"):
                db.delete_agent(a["id"]); st.rerun()

def show_report(rep, key):
    """Everything in a report ZIP: report text, figures, every table (findings included)."""
    if rep.get("report_markdown"):
        st.markdown(rep["report_markdown"])
    for fname, png in (rep.get("figures") or {}).items():
        st.image(png, caption=fname)
    for tname, df in (rep.get("tables") or {}).items():
        with st.expander(f"{tname} ({len(df)} rows)"):
            st.dataframe(df, use_container_width=True)


with tab_eval:
    if not agents:
        st.info("Save a submission first.")
    else:
        st.subheader("Compare multiple agents")
        picked = st.multiselect("Agents (select at least two)", list(labels), format_func=labels.get, key="cmp_agents")
        if st.button("Compare agents", type="primary", disabled=len(picked) < 2):
            try:
                with st.spinner("Evaluating and comparing..."):
                    st.session_state["cmp"] = compare.compare_agents(db, picked)
            except ValueError as e:
                st.session_state.pop("cmp", None); st.error(str(e))
        if len(picked) < 2:
            st.caption("Select at least two agents to compare.")
        cmp = st.session_state.get("cmp")
        if cmp:
            st.header("Combined results")
            show_report(cmp["combined"], "cmp")
            st.header("Individual results")
            for a_id, e_id in cmp["individual"].items():
                with st.expander(f"{labels.get(a_id, a_id)}: evaluation #{e_id}"):
                    show_report(service.load_report(db, e_id), f"cmp_{e_id}")
            st.download_button("Download comparison report (zip)", cmp["zip_bytes"], file_name="comparison_report.zip")
        st.divider()
        st.subheader("Evaluate one agent")
        aid = st.selectbox("Agent", list(labels), format_func=labels.get)
        if st.button("Run evaluation"):
            with st.spinner("Scoring..."):
                service.evaluate(db, aid)
        evals = db.list_evaluations(aid)
        if not evals:
            st.info("No evaluation run yet for this agent.")
        else:
            eid = st.selectbox("Evaluation", [e["id"] for e in evals],
                               format_func=lambda i: next(f"#{e['id']} {e['created_at']} [{e['status']}]" for e in evals if e["id"] == i))
            ev = db.get_evaluation(eid)
            (st.success if ev["status"] == "ok" else st.warning if ev["status"] == "empty" else st.error)(ev["message"])
            if ev["status"] == "ok":
                st.subheader("Metric Evaluation")
                show_report(service.load_report(db, eid), f"one_{eid}")
                st.download_button("Download per-agent comparison (xlsx)", service.export_comparison_xlsx(db, eid),
                                   file_name=f"{labels[aid].split(' (')[0]}_comparison_eval_{eid}.xlsx".replace(" ", "_"))
            else:
                fr = service.load_frames(ev)
                if len(fr["integrity"]):
                    st.subheader("Integrity issues (excluded / not scored)")
                    st.dataframe(fr["integrity"], use_container_width=True)
            if ev["report_zip"]:
                st.download_button("Download full report (zip)", ev["report_zip"], file_name=f"report_eval_{eid}.zip")