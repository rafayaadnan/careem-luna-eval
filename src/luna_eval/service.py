"""Backend layer: stores submissions through the database layer and runs the evaluation pipeline on them."""
import io
import json
import os
import tempfile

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


def evaluate(db: Database, agent_id, provenance="luna_real"):
    """Run the pipeline on the stored files of one agent; persist and return the evaluation id."""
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
        P.CONFIG["data_provenance"] = provenance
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


def load_frames(evaluation):
    """Stored evaluation -> {'metrics','ranking','integrity'} DataFrames (empty when absent)."""
    return {k: pd.read_json(io.StringIO(evaluation[f"{k}_json"]), orient="records") if evaluation.get(f"{k}_json") else pd.DataFrame()
            for k in ("metrics", "ranking", "integrity")}
