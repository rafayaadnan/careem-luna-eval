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
    r.add_argument("--provenance", choices=["synthetic", "luna_real"], default="luna_real",
                   help="printed in the report header")

    s = sub.add_parser("selftest", help="run the pipeline on synthetic runs with injected faults and assert the metrics")
    s.add_argument("--golden", required=True, help="path to a golden dataset (.csv/.xlsx)")
    s.add_argument("--output", default="outputs/SelfTest_Results", help="self-test output folder")

    a = ap.parse_args(argv)
    if a.cmd == "run":
        P.CONFIG.update(input_dir=a.input, output_dir=a.output, data_provenance=a.provenance)
        P.main()
        return 0
    P.CONFIG["selftest_dir"] = a.output
    _, ok = P.run_selftest(P._golden_for_selftest(a.golden))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
