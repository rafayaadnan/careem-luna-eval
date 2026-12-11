"""CI test: the pipeline's built-in self-test (synthetic runs with injected faults) must pass."""
import io
import zipfile
from pathlib import Path

import pandas as pd

from luna_eval import pipeline as P

GOLDEN = Path(__file__).parent.parent / "examples" / "sample_golden_dataset.csv"


def test_selftest_all_checks_pass(tmp_path):
    P.CONFIG["selftest_dir"] = str(tmp_path / "selftest")
    _, ok = P.run_selftest(P._golden_for_selftest(str(GOLDEN)))
    assert ok


def test_empty_template_is_reported_not_scored(tmp_path):
    P.CONFIG.update(input_dir=str(tmp_path), output_dir=str(tmp_path / "out"))
    (tmp_path / "g.csv").write_bytes(GOLDEN.read_bytes())
    tpl = GOLDEN.parent / "test_runs_template.xlsx"
    (tmp_path / "runs.xlsx").write_bytes(tpl.read_bytes())
    res = P.main()
    assert res["empty"] is True


def test_public_view_keeps_pooled_rows_and_drops_columns():
    df = pd.DataFrame({"prd_id": ["PRD-NB", "ALL"], "kind": ["SDS", "SDS"], "value": [1, 2]})
    out = P.public_view(df)
    assert list(out.columns) == ["value"] and out.value.tolist() == [2]
    assert list(df.columns) == ["prd_id", "kind", "value"]   # input is not modified
    plain = pd.DataFrame({"kind": ["safety"], "value": [3]})
    assert P.public_view(plain).to_dict("records") == [{"value": 3}]


def test_report_zip_is_whole_agent_only(tmp_path):
    P.CONFIG["selftest_dir"] = str(tmp_path / "selftest")
    res, _ = P.run_selftest(P._golden_for_selftest(str(GOLDEN)))
    with zipfile.ZipFile(str(tmp_path / "selftest") + ".zip") as z:
        files = {n: z.read(n) for n in z.namelist()}
    assert not [n for n in files if n.startswith("EXAMPLE_")]

    tables = {n: pd.read_csv(io.BytesIO(b)) for n, b in files.items() if n.endswith(".csv")}
    sheets = pd.read_excel(io.BytesIO(files["Benchmark_Report.xlsx"]), sheet_name=None)
    for name, df in [*tables.items(), *sheets.items()]:
        assert not {"prd_id", "kind", "data_provenance"} & set(df.columns), name
        assert not df.isin(["ALL"]).any().any(), name

    # row-level tables keep every row; summary tables have one row per variant
    assert len(tables["Executions.csv"]) == len(res["ex"])
    assert len(tables["Checks.csv"]) == len(res["checks"])
    assert len(tables["Findings.csv"]) == len(res["issues"])
    assert len(tables["LLM_Judge_Input_Pack.csv"]) == len(res["ex"])
    for name in ("Metrics_Wide.csv", "Metric_Labels.csv", "Variant_Ranking.csv", "Evidence_Coverage.csv"):
        assert len(tables[name]) == 3, name
    assert tables["Evidence_Coverage.csv"].executions.sum() == len(res["ex"])

    report = files["REPORT.md"].decode("utf-8")
    for banned in ("prd_id", "| kind |", "All PRDs", "| ALL |", "provenance", "synthetic data"):
        assert banned not in report, banned