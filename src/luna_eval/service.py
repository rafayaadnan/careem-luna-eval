"""Backend layer: stores submissions through the database layer and runs the evaluation pipeline on them."""
import io
import json
import os
import tempfile
import zipfile

import pandas as pd

from . import pipeline as P
from .db import VARIANTS, Database


def submit(db: Database, name, description, golden, runs, judge=None):
    """golden: (filename, bytes). runs / judge: {variant: (filename, bytes)}. Returns agent_id.
    Re-submitting an existing agent name replaces the files for the slots provided."""
    name = (name or "").strip()
    if not name: raise ValueError("Agent name is required.")
    if golden is None: raise ValueError("A golden dataset is required.")
    runs = {v: f for v, f in (runs or {}).items() if f}
    if not runs: raise ValueError("Upload at least one test-run file.")
    aid = db.upsert_agent(name, (description or "").strip())
    db.save_file(aid, "golden", "", *golden)
    for v, f in runs.items(): db.save_file(aid, "runs", v, *f)
    for v, f in (judge or {}).items():
        if f: db.save_file(aid, "judge", v, *f)
    return aid


def _tables(f):
    return P.classify(P.read_any(f["filename"], f["content"]))


def evaluate(db: Database, agent_id):
    """Run the pipeline on the latest saved files of one agent; persist and return the evaluation id."""
    files = db.get_files(agent_id)
    hashes = {f"{f['kind']}:{f['variant'] or 'all'}:{f['filename']}": f["sha256"][:16] for f in files}
    base = dict(pipeline_version=P.CONFIG["pipeline_version"], checks_version=P.CONFIG["checks_version"],
                input_hashes=json.dumps(hashes))
    try:
        golden, runs, jrows = [], [], []
        for f in files:
            gold, rn, judge, luna = _tables(f)
            if f["kind"] == "golden": golden += [d for _, d in gold]
            elif f["kind"] == "runs":
                for _, d in rn:
                    d = d.copy(); d["agent_variant"] = f["variant"]   # the upload slot defines the variant
                    runs.append(d)
            else:
                for x in (P.judge_table_to_rows(judge) if judge else None, P.luna_export_to_judge_rows(luna) if luna else None):
                    if x is not None and len(x): jrows.append(x)
        if not golden: raise ValueError("The golden dataset file has no recognisable columns (test_case_id, expected_decision, ...).")
        if not runs: raise ValueError("No test-run file with recognisable columns (execution_id, test_case_id, actual_output_json, ...).")
        res = P.run_pipeline(pd.concat(golden, ignore_index=True), pd.concat(runs, ignore_index=True),
                             pd.concat(jrows, ignore_index=True) if jrows else None, hashes)
        integ = res["integrity"].to_json(orient="records")
        if res["empty"]:
            return db.save_evaluation(agent_id, status="empty", integrity_json=integ, **base,
                                      message="No executed rows: the test-run files still look like empty templates.")
        with tempfile.TemporaryDirectory() as tmp:
            zpath, _, _ = P.build_report(res, os.path.join(tmp, "report"))
            zbytes = open(zpath, "rb").read()
        return db.save_evaluation(agent_id, status="ok", message=f"{len(res['ex'])} executions scored", integrity_json=integ,
                                  metrics_json=res["metrics"].to_json(orient="records"),
                                  ranking_json=res["ranking"].to_json(orient="records"), report_zip=zbytes, **base)
    except Exception as e:  # recorded, never silently dropped
        return db.save_evaluation(agent_id, status="error", message=f"{type(e).__name__}: {e}", **base)


def load_report(db: Database, evaluation_id):
    """Stored report -> {'tables': {name: DataFrame}, 'report_markdown': str, 'figures': {filename: PNG bytes},
    'zip_bytes': bytes}. Raises ValueError if the evaluation is unknown or produced no report."""
    ev = db.get_evaluation(evaluation_id)
    if ev is None: raise ValueError(f"Evaluation {evaluation_id} not found.")
    if not ev["report_zip"]: raise ValueError(f"Evaluation {evaluation_id} has no report: {ev['message']}")
    with zipfile.ZipFile(io.BytesIO(ev["report_zip"])) as z:
        return {"tables": pd.read_excel(io.BytesIO(z.read("Benchmark_Report.xlsx")), sheet_name=None),
                "report_markdown": z.read("REPORT.md").decode("utf-8"),
                "figures": {n: z.read(n) for n in z.namelist() if n.endswith(".png")},
                "zip_bytes": ev["report_zip"]}


def load_frames(evaluation):
    """Stored evaluation -> {'metrics','ranking','integrity'} DataFrames (empty when absent)."""
    return {k: pd.read_json(io.StringIO(evaluation[f"{k}_json"]), orient="records") if evaluation.get(f"{k}_json") else pd.DataFrame()
            for k in ("metrics", "ranking", "integrity")}


def comparison_tables(frames):
    """One agent's metrics as metric x variant tables: values and calculated/proxy/unavailable labels."""
    m = P.public_view(frames["metrics"])
    if m.empty: return None, None
    g = m.groupby(["metric", "agent_variant"], dropna=False)
    cols = [v for v in VARIANTS if v in set(m.agent_variant)] + sorted(set(m.agent_variant) - set(VARIANTS))
    return g["value"].first().unstack("agent_variant")[cols].round(2), g["label"].first().unstack("agent_variant")[cols]


def export_comparison_xlsx(db: Database, evaluation_id):
    """One evaluation file per agent: every metric compared across its variants (bytes of an .xlsx)."""
    ev = db.get_evaluation(evaluation_id)
    agent = db.get_agent(ev["agent_id"])
    fr = load_frames(ev)
    vals, labs = comparison_tables(fr)
    if vals is None: raise ValueError("This evaluation has no metrics to export.")
    info = pd.DataFrame([("Agent", agent["name"]), ("Description", agent["description"]), ("Evaluation id", ev["id"]),
                         ("Evaluated at (UTC)", ev["created_at"]), ("Pipeline version", ev["pipeline_version"]),
                         ("Checks version", ev["checks_version"]), ("Input files (sha256 prefix)", ev["input_hashes"]),
                         ("Reading the table", "Rows are metrics, columns are variants. Lower is better only for latency and malformed-output rate. "
                                               "Labels sheet: calculated / proxy / not_applicable per cell.")],
                        columns=["field", "value"])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        info.to_excel(xw, sheet_name="Info", index=False)
        vals.reset_index().to_excel(xw, sheet_name="Comparison", index=False)
        labs.reset_index().to_excel(xw, sheet_name="Labels", index=False)
        if len(fr["ranking"]): P.public_view(fr["ranking"]).to_excel(xw, sheet_name="Ranking", index=False)
        if len(fr["integrity"]): fr["integrity"].drop(columns=["prd_id", "kind"], errors="ignore").to_excel(xw, sheet_name="Integrity", index=False)
    return buf.getvalue()