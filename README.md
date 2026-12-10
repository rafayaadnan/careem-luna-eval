# careem-luna-eval

Evaluation pipeline for the FYP *Comparative Design and Independent Evaluation of Customer-Support Agents on Careem Luna* (SDS: Analysis Layer, Sections 3.5-3.7, 4.3-4.4, 6.2-6.4).

It scores three variants of each Luna agent (**instructions**, **decision_table**, **hybrid**) from exported Luna data. It runs outside Luna and never writes back to it.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1. prove the pipeline works (synthetic runs with injected faults, asserts the metrics)
luna-eval selftest --golden examples/sample_golden_dataset.csv

# 2. score real exports: drop the golden dataset, filled test-run file(s) and optional judge export into inputs/
luna-eval run --input inputs --output outputs/Luna_Benchmark_Results --provenance luna_real
pytest
```

Input files (`.xlsx`, `.csv` or `.zip`) are classified by their columns, so file names don't matter. A test-run file that is still an empty template is reported as "not executed" and not scored.

## What it computes

| SDS item | Where |
|---|---|
| 6.2 Parse -> Identify -> Map -> Validate | `normalise_*`, `FIELD_ALIASES` in `pipeline.py` |
| 6.3 Deterministic checks (correct decision, values, forbidden claims, claimed actions vs tool trace) | `run_checks`, `CLAIM_RULES` |
| 6.4 The 7 metrics: Task Success Rate, Workflow Adherence, Authorization Compliance, Tool Selection Accuracy, Tool Argument Accuracy, pass^3, Average Latency | `compute_metrics` |
| Calculated / proxy / unavailable labels (principle 3) | `_label` |
| Version stamps on every metric (principle 4) | `stamp`, `versions_table` |
| 5.3 Integrity rules (unmatched, duplicate, not-executed rows excluded and reported) | `process_executions` |
| 3.6 LLM judge: export pack for Luna, ingestion, judge-vs-deterministic comparison | `judge_input_pack`, `join_judge`, `judge_summary` |
| 3.7 Report: tables, figures, findings, version record (zip) | `build_report` |
| Hybrid no-match rate (SDS 3.3.3) | metric `S7`, needs `decision_source` / `table_row_matched` in the output |

## Layout

```
src/luna_eval/pipeline.py   the pipeline (refactored from the Colab notebook, logic unchanged)
src/luna_eval/cli.py        luna-eval run | selftest
examples/                   sanitised sample golden dataset + empty test-run template
tests/                      self-test as a pytest test
inputs/  outputs/           git-ignored: real exports and results stay local
.github/workflows/ci.yml    pytest + self-test on Python 3.11 / 3.12
```

## Data protection (SDS 9)

Real Luna exports must stay on Careem hardware and are git-ignored (`inputs/`, `outputs/`, `*.zip`). `examples/sample_golden_dataset.csv` has long numeric IDs hashed and "real ticket" references removed, but the scenario text is otherwise unchanged: review it before pushing to a public repo, or keep the repo private.

## Adding a PRD / output schema

Add aliases to `FIELD_ALIASES` (and tools to `TOOL_RESOURCE_MAP`) in `pipeline.py`. No core code changes are needed. The golden dataset needs a `prd_id`, an `expected_decision` and the `*_json` expectation columns shown in the example.

## Known gaps / to verify

- Only the self-test has been run, on synthetic data. No real Luna export has gone through it yet.
- The Box "How to use app" workflow returns `resolution_actions` JSON. Check that `normalise_output` maps it to the canonical fields (decision, handover, reply) before trusting TSR for that PRD; add aliases if not.
- Latency, workflow and tool metrics depend on the traces present in the Luna export. Missing traces are labelled `proxy`/`unavailable`, never scored as 0.
- LLM-judge scores are produced in Luna Test Lab; the pipeline only ingests and compares them.
