"""CI test: the pipeline's built-in self-test (synthetic runs with injected faults) must pass."""
from pathlib import Path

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
