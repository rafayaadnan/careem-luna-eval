# careem-luna-eval

Evaluation pipeline for the FYP *Comparative Design and Independent Evaluation of Customer-Support Agents on Careem Luna* (SDS: Analysis Layer, Sections 3.5-3.7, 4.3-4.4, 6.2-6.4).

It scores three variants of each Luna agent (**instructions**, **decision_table**, **hybrid**) from exported Luna data. It runs outside Luna and never writes back to it.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,app]"

# 0. web app (upload files, store them, run the evaluation, browse results)
streamlit run app/streamlit_app.py

# 1. prove the pipeline works (synthetic runs with injected faults, asserts the metrics)
luna-eval selftest --golden examples/sample_golden_dataset.csv

# 2. score real exports: drop the golden dataset, filled test-run file(s) and optional judge export into inputs/
luna-eval run --input inputs --output outputs/Luna_Benchmark_Results
pytest
```

Input files (`.xlsx`, `.csv` or `.zip`) are classified by their columns, so file names don't matter. A test-run file that is still an empty template is reported as "not executed" and not scored.

## Architecture (frontend / backend / database)

```
app/streamlit_app.py        FRONTEND  Streamlit: 1 New submission, 2 Stored data, 3 Evaluate and results
src/luna_eval/service.py    BACKEND   submit() validates and stores; evaluate() runs the pipeline; load_report() reads a stored report
src/luna_eval/db.py         DATABASE  SQLite (data/luna_eval.db, git-ignored): agents, files, evaluations
src/luna_eval/pipeline.py   the evaluation logic (SDS sections 6.2-6.4); knows nothing about the database or UI
```

- **Submission:** agent name + short description, **one golden dataset for all three variants**, and per variant (instructions / decision_table / hybrid) a test-run file plus an optional LLM-judge export.
- **Database:** every file is stored by agent and variant (`golden` is shared), with a SHA-256 and upload time. Each variant keeps its own test-run file. Re-submitting the same agent name replaces the file in each slot you upload and leaves the others.
- **Variant assignment:** the upload slot sets `agent_variant` for that file's rows, overriding any column in the file.
- **Per-agent result file:** the Evaluate tab exports one `.xlsx` per agent: `Comparison` (every whole-agent metric as a row, the three variants as columns), `Labels` (calculated / proxy / not_applicable per cell), `Ranking`, `Integrity` and `Info` (versions, input hashes).
- **Whole-agent results only:** reports and downloads pool all PRDs and have no `prd_id` or `kind` columns.
- **Backend calls:** `service.evaluate(db, agent_id)` scores the latest saved files and returns an evaluation id. `service.load_report(db, evaluation_id)` returns `tables`, `report_markdown`, `figures` and `zip_bytes`, and raises `ValueError` if that evaluation produced no report.
- **Results:** each evaluation stores the metrics, ranking, integrity issues and the report zip, so results can be compared over time. Failed evaluations are stored with their error message.
- The backend is a Python service layer, not an HTTP server. If you later need an API, wrap `service.py` in FastAPI without touching the other layers.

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
tests/                      pytest: self-test, backend round trip, app smoke test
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