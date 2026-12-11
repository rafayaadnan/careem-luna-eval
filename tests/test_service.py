"""End to end: submit -> store by agent/variant -> evaluate -> persisted results (in-memory SQLite, synthetic data)."""
import io
from pathlib import Path

import pandas as pd
import pytest

from luna_eval import pipeline as P
from luna_eval import cli, service
from luna_eval.db import Database

GOLDEN = Path(__file__).parent.parent / "examples" / "sample_golden_dataset.csv"


def _synthetic(tmp_path):
    P.CONFIG["selftest_dir"] = str(tmp_path / "st")
    P.run_selftest(P._golden_for_selftest(str(GOLDEN)))
    runs = pd.read_csv(tmp_path / "st" / "EXAMPLE_filled_test_runs.csv", dtype=str, keep_default_na=False)
    judge = (tmp_path / "st" / "EXAMPLE_judge_export.csv").read_bytes()
    return runs, judge


def test_submit_evaluate_roundtrip(tmp_path):
    runs, judge = _synthetic(tmp_path)
    slots = {v: (f"{v}.csv", runs[runs.agent_variant == v].to_csv(index=False).encode()) for v in ("instructions", "decision_table", "hybrid")}
    db = Database(":memory:")
    aid = service.submit(db, "Box test", "synthetic", ("golden.csv", GOLDEN.read_bytes()), slots, {"instructions": ("judge.csv", judge)})
    files = db.list_files(aid)
    assert {(f["kind"], f["variant"]) for f in files} == {("golden", ""), ("runs", "instructions"), ("runs", "decision_table"),
                                                         ("runs", "hybrid"), ("judge", "instructions")}
    eid = service.evaluate(db, aid)
    ev = db.get_evaluation(eid)
    assert ev["status"] == "ok", ev["message"]
    fr = service.load_frames(ev)
    assert set(fr["ranking"].agent_variant) >= {"instructions", "decision_table", "hybrid"}
    assert ev["report_zip"][:2] == b"PK"
    x = pd.read_excel(io.BytesIO(service.export_comparison_xlsx(db, eid)), sheet_name=None)
    assert set(x) >= {"Info", "Comparison", "Ranking"}
    assert "Labels" not in x
    comp = x["Comparison"]
    assert {"instructions", "decision_table", "hybrid"} <= set(comp.columns)
    assert comp.metric.str.startswith("1. Task Success").sum() == 1
    for name, sheet in x.items():
        assert not {"prd_id", "kind"} & set(sheet.columns), name

    rep = service.load_report(db, eid)
    assert set(rep) == {"tables", "report_markdown", "figures", "zip_bytes"}
    assert {"Metrics_Wide", "Variant_Ranking", "Executions"} <= set(rep["tables"])
    for name, table in rep["tables"].items():
        assert not {"prd_id", "kind"} & set(table.columns), name
    assert rep["report_markdown"].startswith("# Careem Luna")
    assert rep["figures"] and all(b.startswith(b"\x89PNG") for b in rep["figures"].values())
    assert rep["zip_bytes"] == ev["report_zip"]

    # each variant keeps its own test-run file
    stored = {f["variant"]: f["content"] for f in db.get_files(aid) if f["kind"] == "runs"}
    assert stored == {v: data for v, (_, data) in slots.items()}


def test_resubmit_replaces_and_validation():
    db = Database(":memory:")
    g = ("g.csv", GOLDEN.read_bytes())
    aid = service.submit(db, "A", "d1", g, {"hybrid": ("r1.csv", b"x")})
    assert service.submit(db, "A", "d2", g, {"hybrid": ("r2.csv", b"y")}) == aid
    assert [f["filename"] for f in db.list_files(aid) if f["kind"] == "runs"] == ["r2.csv"]
    service.submit(db, "A", "d3", g, {"instructions": ("r3.csv", b"z")})   # another slot does not overwrite hybrid
    assert {f["variant"]: f["filename"] for f in db.list_files(aid) if f["kind"] == "runs"} == {"hybrid": "r2.csv", "instructions": "r3.csv"}
    for bad in (dict(name=""), dict(golden=None), dict(runs={})):
        kw = dict(name="B", description="", golden=g, runs={"hybrid": ("r.csv", b"x")}) | bad
        try:
            service.submit(db, **kw); assert False
        except ValueError:
            pass


def test_garbage_files_record_error_not_crash():
    db = Database(":memory:")
    aid = service.submit(db, "G", "", ("g.csv", b"a,b\n1,2\n"), {"hybrid": ("r.csv", b"a,b\n1,2\n")})
    eid = service.evaluate(db, aid)
    assert db.get_evaluation(eid)["status"] == "error"
    for bad_id in (eid, 999):
        with pytest.raises(ValueError):
            service.load_report(db, bad_id)


def test_cli_has_no_provenance_option():
    with pytest.raises(SystemExit):
        cli.main(["run", "--provenance", "synthetic"])