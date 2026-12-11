"""compare_agents: pooling, ranking, whole-agent output and ZIP layout.
service.evaluate / service.load_report are stubbed, so these tests only exercise compare.py."""
import io
import zipfile

import pandas as pd
import pytest

from luna_eval import compare, service
from luna_eval.db import Database

TSR, PASS3, LAT = "1. Task Success Rate", "6. pass^3", "7. Average Response Latency"


def _rows(variant, tsr, pass3, lat, extra=()):
    """tsr / pass3: (numerator, denominator); lat: (total_seconds, runs). Metrics_Long rows as load_report returns them."""
    def r(metric, nd, unit, factor=100):
        n, d = nd
        return dict(metric=metric, agent_variant=variant, value=(n / d * factor) if d else float("nan"), unit=unit,
                    numerator=n, denominator=d, n_executions=d, n_evaluable=d, label="calculated")
    return [r(TSR, tsr, "%"), r(PASS3, pass3, "% of scenarios"), r(LAT, lat, "seconds", 1), *extra]


@pytest.fixture
def setup(monkeypatch):
    """Two agents; the stub 'reports' are keyed by evaluation id."""
    db = Database(":memory:")
    a = db.upsert_agent("Box", "")
    b = db.upsert_agent("Wallet", "")
    reports, calls = {}, []

    def fake_evaluate(db_, agent_id, *args, **kw):
        calls.append(agent_id)
        return 100 + agent_id

    def fake_load_report(db_, evaluation_id):
        rep = reports[evaluation_id]
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as z:
            z.writestr("REPORT.md", f"individual report {evaluation_id}")
            z.writestr("Metrics_Long.csv", "metric\n")
            z.writestr("../evil.txt", "x")          # must never be unpacked outside its folder
        return {"tables": {"Metrics_Long": rep}, "report_markdown": "", "figures": {}, "zip_bytes": zbuf.getvalue()}

    monkeypatch.setattr(service, "evaluate", fake_evaluate)
    monkeypatch.setattr(service, "load_report", fake_load_report, raising=False)
    return db, a, b, reports, calls


def _set(reports, agent_id, rows):
    reports[100 + agent_id] = pd.DataFrame(rows)


def test_requires_at_least_two_agents(setup):
    db, a, b, *_ = setup
    for bad in ([], [a], [a, a]):
        with pytest.raises(ValueError):
            compare.compare_agents(db, bad)
    with pytest.raises(ValueError):
        compare.compare_agents(db, [a, 9999])


def test_pools_numerators_and_denominators_not_percentages(setup):
    db, a, b, reports, calls = setup
    # hybrid: agent A 9/10 = 90 %, agent B 1/90 = 1.1 %  -> pooled 10/100 = 10 % (an average of percentages would give ~46 %)
    _set(reports, a, _rows("hybrid", (9, 10), (3, 3), (20.0, 10)))      # mean 2 s
    _set(reports, b, _rows("hybrid", (1, 90), (0, 30), (900.0, 90)))    # mean 10 s
    out = compare.compare_agents(db, [a, b])
    m = out["combined"]["tables"]["Metrics_Long"].set_index("metric")
    assert m.loc[TSR, "numerator"] == 10 and m.loc[TSR, "denominator"] == 100
    assert m.loc[TSR, "value"] == pytest.approx(10.0)
    assert m.loc[PASS3, "value"] == pytest.approx(3 / 33 * 100)
    assert m.loc[LAT, "value"] == pytest.approx(920 / 100)               # total seconds / total runs, not (2 + 10) / 2
    assert calls == [a, b]
    assert out["individual"] == {a: 100 + a, b: 100 + b}


def test_ranking_tsr_then_pass3_then_latency(setup):
    db, a, b, reports, _ = setup
    rows_a = (_rows("instructions", (8, 10), (2, 3), (50.0, 10)) +       # TSR 80, pass3 66.7, 5 s
              _rows("decision_table", (8, 10), (2, 3), (20.0, 10)) +     # tie on TSR and pass3, faster -> beats instructions
              _rows("hybrid", (9, 10), (1, 3), (90.0, 10)))              # best TSR -> rank 1
    _set(reports, a, rows_a)
    _set(reports, b, _rows("hybrid", (0, 0), (0, 0), (0.0, 0)))          # contributes no evidence
    rk = compare.compare_agents(db, [a, b])["combined"]["tables"]["Variant_Ranking"]
    assert list(rk.agent_variant) == ["hybrid", "decision_table", "instructions"]
    assert list(rk["rank"]) == [1, 2, 3]
    out = compare.compare_agents(db, [a, b])["combined"]["report_markdown"]
    assert "Best pooled variant: hybrid" in out


def test_pass3_breaks_tsr_tie(setup):
    db, a, b, reports, _ = setup
    _set(reports, a, _rows("instructions", (5, 10), (1, 3), (10.0, 10)) + _rows("hybrid", (5, 10), (2, 3), (90.0, 10)))
    _set(reports, b, _rows("instructions", (5, 10), (1, 3), (10.0, 10)) + _rows("hybrid", (5, 10), (2, 3), (90.0, 10)))
    rk = compare.compare_agents(db, [a, b])["combined"]["tables"]["Variant_Ranking"]
    assert rk.iloc[0].agent_variant == "hybrid"                           # higher pass^3 wins despite worse latency


def test_whole_agent_only_no_prd_or_kind(setup):
    db, a, b, reports, _ = setup
    base = pd.DataFrame(_rows("hybrid", (4, 10), (1, 3), (10.0, 10)))
    with_prd = pd.concat([base.assign(prd_id="ALL", kind="SDS"),
                          base.assign(prd_id="PRD1", kind="SDS", numerator=10, denominator=10)], ignore_index=True)
    reports[100 + a] = with_prd                                           # per-PRD rows must be ignored
    _set(reports, b, _rows("hybrid", (6, 10), (2, 3), (30.0, 10)))
    out = compare.compare_agents(db, [a, b])
    for name, df in out["combined"]["tables"].items():
        assert not {"prd_id", "kind"} & set(df.columns), name
    m = out["combined"]["tables"]["Metrics_Long"].set_index("metric")
    assert m.loc[TSR, "numerator"] == 10 and m.loc[TSR, "denominator"] == 20
    text = out["combined"]["report_markdown"]
    assert "All PRDs" not in text and "prd_id" not in text and "PRD1" not in text


def test_zip_has_combined_and_each_individual_report(setup):
    db, a, b, reports, _ = setup
    _set(reports, a, _rows("hybrid", (4, 10), (1, 3), (10.0, 10)))
    _set(reports, b, _rows("hybrid", (6, 10), (2, 3), (30.0, 10)))
    out = compare.compare_agents(db, [a, b])
    z = zipfile.ZipFile(io.BytesIO(out["zip_bytes"]))
    names = set(z.namelist())
    assert {"combined/REPORT.md", "combined/Variant_Ranking.csv", "combined/Comparison_Report.xlsx"} <= names
    assert f"individual/Box__eval{100 + a}/REPORT.md" in names
    assert f"individual/Wallet__eval{100 + b}/Metrics_Long.csv" in names
    assert not any(".." in n for n in names)
    assert z.read(f"individual/Box__eval{100 + a}/REPORT.md") == f"individual report {100 + a}".encode()
    assert set(out["combined"]) == {"tables", "report_markdown", "figures"}
    assert all(k.endswith(".png") and v[:8] == b"\x89PNG\r\n\x1a\n" for k, v in out["combined"]["figures"].items())


def test_unusable_evaluation_names_the_agent(setup, monkeypatch):
    db, a, b, reports, _ = setup
    _set(reports, a, _rows("hybrid", (4, 10), (1, 3), (10.0, 10)))

    def boom(db_, eid):
        raise ValueError("evaluation failed")
    monkeypatch.setattr(service, "load_report", boom, raising=False)
    with pytest.raises(ValueError, match="Box"):
        compare.compare_agents(db, [a, b])