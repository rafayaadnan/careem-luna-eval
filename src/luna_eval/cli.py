"""Command line entry point: `luna-eval run` and `luna-eval selftest`."""
import argparse
import sys

from . import pipeline as P


def main(argv=None):
    ap = argparse.ArgumentParser(prog="luna-eval", description="Careem Luna agent-variant benchmark pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="score Luna exports (golden dataset + filled test runs + optional judge export)")
    r.add_argument("--input", default="inputs", help="folder with .xlsx/.csv/.zip exports (default: inputs)")
    r.add_argument("--output", default="outputs/Luna_Benchmark_Results", help="results folder")

    pr = sub.add_parser("prepare", help="split a multi-PRD golden dataset per agent and convert Luna-native run exports")
    pr.add_argument("--golden", required=True, help="golden dataset (.xlsx/.csv), may contain several PRDs")
    pr.add_argument("--runs", nargs="+", required=True, help="native test-run files; the variant is read from the file name")
    pr.add_argument("--output", default="inputs/prepared", help="folder for the per-agent golden files and converted runs")

    s = sub.add_parser("selftest", help="run the pipeline on synthetic runs with injected faults and assert the metrics")
    s.add_argument("--golden", required=True, help="path to a golden dataset (.csv/.xlsx)")
    s.add_argument("--output", default="outputs/SelfTest_Results", help="self-test output folder")

    a = ap.parse_args(argv)
    if a.cmd == "run":
        P.CONFIG.update(input_dir=a.input, output_dir=a.output)
        P.main()
        return 0
    if a.cmd == "prepare":
        import json
        from . import prepare as PR
        print(json.dumps(PR.prepare(a.golden, a.runs, a.output), indent=2))
        return 0
    P.CONFIG["selftest_dir"] = a.output
    _, ok = P.run_selftest(P._golden_for_selftest(a.golden))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
