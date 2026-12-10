"""Frontend: upload per-variant test runs, judge results and the dataset; browse stored files; run the evaluation."""
import streamlit as st

from luna_eval import service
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

with tab_eval:
    if not agents:
        st.info("Save a submission first.")
    else:
        aid = st.selectbox("Agent", list(labels), format_func=labels.get)
        prov = st.radio("Data provenance (printed in the report)", ["luna_real", "synthetic"], horizontal=True)
        if st.button("Run evaluation", type="primary"):
            with st.spinner("Scoring..."):
                service.evaluate(db, aid, prov)
        evals = db.list_evaluations(aid)
        if not evals:
            st.info("No evaluation run yet for this agent.")
        else:
            eid = st.selectbox("Evaluation", [e["id"] for e in evals],
                               format_func=lambda i: next(f"#{e['id']} {e['created_at']} [{e['status']}]" for e in evals if e["id"] == i))
            ev = db.get_evaluation(eid)
            (st.success if ev["status"] == "ok" else st.warning if ev["status"] == "empty" else st.error)(ev["message"])
            fr = service.load_frames(ev)
            if len(fr["ranking"]):
                st.subheader("Variant ranking")
                st.dataframe(fr["ranking"], use_container_width=True)
            if len(fr["metrics"]):
                st.subheader("SDS metrics")
                m = fr["metrics"]; m = m[m["kind"] == "SDS"] if "kind" in m else m
                idx = [c for c in ("prd_id", "agent_variant", "agent_version") if c in m.columns]
                st.dataframe(m.pivot_table(index=idx, columns="metric", values="value", aggfunc="first").reset_index(),
                             use_container_width=True)
            if len(fr["integrity"]):
                st.subheader("Integrity issues (excluded / not scored)")
                st.dataframe(fr["integrity"], use_container_width=True)
            if ev["status"] == "ok":
                st.download_button("Download per-agent comparison (xlsx)", service.export_comparison_xlsx(db, eid),
                                   file_name=f"{labels[aid].split(' (')[0]}_comparison_eval_{eid}.xlsx".replace(" ", "_"))
            if ev["report_zip"]:
                st.download_button("Download full report (zip)", ev["report_zip"], file_name=f"report_eval_{eid}.zip")
