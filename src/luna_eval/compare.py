"""Multi-agent comparison: evaluates two or more agents and pools their results per variant.

Whole-agent results only (no PRD / Kind columns). Percentages are never averaged: for every metric the
numerators and denominators of all agents are summed per variant and the value is recomputed from the
sums (latency = total seconds / total runs). Scoring and metric logic live in pipeline.py and are untouched.
"""
import io
import re
import zipfile

import numpy as np
import pandas as pd

from . import pipeline as P
from . import service

REQUIRED_COLS = {"metric", "agent_variant", "numerator", "denominator"}
RANK_ORDER = ["Task Success Rate", "pass^3", "Average Response Latency"]
VARIANT_ORDER = ("instructions", "decision_table", "hybrid")
TSR, PASS3, LATENCY = "1. Task Success Rate", "6. pass^3", "7. Average Response Latency"


# ---------------------------------------------------------------- helpers
def _public(df):
    """Whole-agent view: P.public_view when available, otherwise the same rule locally."""
    fn = getattr(P, "public_view", None)
    if fn is not None:
        return fn(df)
    d = df.copy()
    if "prd_id" in d.columns:
        d = d[d["prd_id"] == "ALL"]
    return d.drop(columns=[c for c in ("prd_id", "kind") if c in d.columns]).reset_index(drop=True)


def _slug(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_") or "agent"


def _is_seconds(metric, unit):
    return str(unit) == "seconds" or "latency" in str(metric).lower()


def _pool_label(labels):
    """Label of a pooled cell, from the labels of the cells that actually contributed data."""
    labels = [str(x) for x in labels]
    if "proxy" in labels: return "proxy"
    if "calculated" in labels: return "calculated"
    if "not_applicable" in labels: return "not_applicable"
    return "unavailable"


def _metrics_of(report, agent_name):
    tables = report.get("tables") or {}
    m = tables.get("Metrics_Long")
    if m is None or len(m) == 0:
        raise ValueError(f"Agent '{agent_name}': the report has no Metrics_Long table to compare.")
    m = _public(m)
    missing = REQUIRED_COLS - set(m.columns)
    if missing:
        raise ValueError(f"Agent '{agent_name}': Metrics_Long is missing columns {sorted(missing)}.")
    return m


def _pool(frames):
    """frames: {agent_name: Metrics_Long}. Sums numerators/denominators per (metric, variant)."""
    per_agent = pd.concat([f.assign(agent=a) for a, f in frames.items()], ignore_index=True)
    for c in ("numerator", "denominator"):
        per_agent[c] = pd.to_numeric(per_agent[c], errors="coerce")
    for c in ("n_executions", "n_evaluable"):
        per_agent[c] = pd.to_numeric(per_agent[c], errors="coerce").fillna(0) if c in per_agent else 0
    if "unit" not in per_agent: per_agent["unit"] = ""
    if "label" not in per_agent: per_agent["label"] = ""
    rows = []
    for (metric, variant), d in per_agent.groupby(["metric", "agent_variant"], dropna=False, sort=False):
        d = d[d["denominator"].fillna(0) > 0] if (d["denominator"].fillna(0) > 0).any() else d
        num, den = d["numerator"].fillna(0).sum(), d["denominator"].fillna(0).sum()
        unit = d["unit"].iloc[0]
        factor = 1 if _is_seconds(metric, unit) else 100
        rows.append({"metric": metric, "agent_variant": variant,
                     "value": (num / den * factor) if den else np.nan, "unit": unit,
                     "numerator": num, "denominator": den,
                     "n_executions": d["n_executions"].sum(), "n_evaluable": d["n_evaluable"].sum(),
                     "label": _pool_label(d["label"]) if den else _pool_label(d["label"][d["label"] == "not_applicable"]),
                     "agents": d["agent"].nunique()})
    pooled = pd.DataFrame(rows)
    vrank = {v: i for i, v in enumerate(VARIANT_ORDER)}
    pooled = (pooled.assign(_v=pooled.agent_variant.map(lambda v: vrank.get(v, len(vrank))))
              .sort_values(["metric", "_v", "agent_variant"]).drop(columns="_v").reset_index(drop=True))
    return per_agent, pooled


def _ranking(pooled):
    """Best variant: Task Success Rate (high), then pass^3 (high), then latency (low). Same order as the per-agent ranking."""
    def pick(metric, col):
        s = pooled[pooled.metric == metric].set_index("agent_variant")
        return s[col]
    variants = list(pooled.agent_variant.unique())
    t = pd.DataFrame({"agent_variant": variants}).set_index("agent_variant")
    t["TSR_%"] = pick(TSR, "value"); t["tsr_k"] = pick(TSR, "numerator"); t["tsr_n"] = pick(TSR, "denominator")
    t["pass3_%"] = pick(PASS3, "value"); t["mean_latency_s"] = pick(LATENCY, "value")
    t = t.reset_index()
    ci = [P.wilson(k, n) if pd.notna(n) and n else (np.nan, np.nan) for k, n in zip(t.tsr_k, t.tsr_n)]
    t["tsr_ci_low"], t["tsr_ci_high"] = [c[0] for c in ci], [c[1] for c in ci]
    t = t.sort_values(["TSR_%", "pass3_%", "mean_latency_s"], ascending=[False, False, True],
                      na_position="last", kind="stable").reset_index(drop=True)
    t.insert(1, "rank", range(1, len(t) + 1))
    best_lo = t.tsr_ci_low.iloc[0] if len(t) else np.nan
    t["statistically_distinguishable_from_best"] = (t.tsr_ci_high < best_lo).fillna(False)
    if len(t): t.loc[0, "statistically_distinguishable_from_best"] = False
    return t


def _comparison(pooled):
    cols = [v for v in VARIANT_ORDER if v in set(pooled.agent_variant)] + sorted(set(pooled.agent_variant) - set(VARIANT_ORDER))
    return pooled.pivot_table(index="metric", columns="agent_variant", values="value", aggfunc="first")[cols].round(2).reset_index()


def _figures(rk, pooled):
    if not getattr(P, "HAS_MPL", False) or rk.empty:
        return {}
    plt = P.plt
    out = {}

    def png(fig):
        buf = io.BytesIO(); fig.savefig(buf, dpi=150, format="png"); plt.close(fig); return buf.getvalue()
    d = rk.dropna(subset=["TSR_%"])
    if len(d):
        fig, ax = plt.subplots(figsize=(7, 4))
        yerr = [(d["TSR_%"] - d.tsr_ci_low).clip(lower=0), (d.tsr_ci_high - d["TSR_%"]).clip(lower=0)]
        ax.bar(d.agent_variant, d["TSR_%"], yerr=yerr, capsize=4, color="#4C78A8")
        ax.set_ylabel("Task Success Rate (%)"); ax.set_ylim(0, 105)
        ax.set_title("Pooled Task Success Rate by variant (95% Wilson CI)"); fig.tight_layout()
        out["fig1_pooled_tsr_by_variant.png"] = png(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, t in ((axs[0], "pass3_%", "pass^3 (% of scenarios)"), (axs[1], "mean_latency_s", "Mean latency (s)")):
        s = rk.set_index("agent_variant")[col]
        ax.bar(s.index, s.fillna(0), color="#59A14F"); ax.set_title(t)
    fig.tight_layout(); out["fig2_pooled_pass3_latency.png"] = png(fig)
    return out


def _markdown(names, eids, rk, pooled, comp):
    best = rk.iloc[0]["agent_variant"] if len(rk) else "n/a"
    md = ["# Careem Luna multi-agent comparison", "",
          f"- Agents compared ({len(names)}): " + ", ".join(f"{n} (evaluation {e})" for n, e in zip(names, eids)),
          f"- Pipeline {P.CONFIG['pipeline_version']}  |  checks {P.CONFIG['checks_version']}",
          "- Pooling: numerators and denominators are summed per variant across agents and the value is recomputed. "
          "Percentages are not averaged. Latency = total seconds / total runs.", "",
          "## Which variant performs best? (Task Success Rate, then pass^3, then latency)",
          f"**Best pooled variant: {best}**", "",
          P.md_table(rk[["agent_variant", "rank", "TSR_%", "tsr_ci_low", "tsr_ci_high", "pass3_%", "mean_latency_s",
                         "statistically_distinguishable_from_best"]]),
          "_Small samples: if the CI overlaps the best variant's, the difference is not statistically distinguishable._", "",
          "## Pooled metrics (metric x variant)", P.md_table(comp, max_rows=100),
          "## Pooled numerators and denominators", P.md_table(pooled[["metric", "agent_variant", "value", "unit", "numerator",
                                                                       "denominator", "label", "agents"]], max_rows=200),
          "## Notes", "- Each agent's own report is in the `individual/` folders of the ZIP.",
          "- Labels: `proxy` if any contributing cell was a proxy; `unavailable` when no agent had evidence for the metric.", ""]
    return "\n".join(md)


def _zip(combined, individual):
    """individual: list of (folder, zip_bytes). Individual reports are unpacked under individual/<folder>/."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("combined/REPORT.md", combined["report_markdown"])
        for name, df in combined["tables"].items():
            z.writestr(f"combined/{name}.csv", df.to_csv(index=False))
        x = io.BytesIO()
        with pd.ExcelWriter(x, engine="openpyxl") as xw:
            for name, df in combined["tables"].items(): df.to_excel(xw, sheet_name=name[:31], index=False)
        z.writestr("combined/Comparison_Report.xlsx", x.getvalue())
        for fname, data in combined["figures"].items():
            z.writestr(f"combined/{fname}", data)
        for folder, zbytes in individual:
            with zipfile.ZipFile(io.BytesIO(zbytes)) as src:
                for info in src.infolist():
                    n = info.filename
                    if info.is_dir() or n.startswith(("/", "\\")) or ".." in n.replace("\\", "/").split("/"):
                        continue  # never write outside the agent's folder
                    z.writestr(f"individual/{folder}/{n}", src.read(info))
    return buf.getvalue()


# ---------------------------------------------------------------- public API
def compare_agents(db, agent_ids):
    """Evaluate each agent on its latest saved data and pool the results per variant.

    Returns {combined: {tables, report_markdown, figures}, individual: {agent_id: evaluation_id}, zip_bytes}.
    """
    ids = list(dict.fromkeys(agent_ids or []))   # drop duplicates, keep order
    if len(ids) < 2:
        raise ValueError("Select at least two different agents to compare.")
    agents = {}
    for aid in ids:
        a = db.get_agent(aid)
        if a is None: raise ValueError(f"Agent {aid} does not exist.")
        agents[aid] = a["name"]

    individual, frames, folders = {}, {}, []
    for aid in ids:
        name = agents[aid]
        eid = service.evaluate(db, aid)
        individual[aid] = eid
        try:
            report = service.load_report(db, eid)
        except Exception as e:
            raise ValueError(f"Agent '{name}': no usable evaluation ({type(e).__name__}: {e})") from e
        frames[name] = _metrics_of(report, name)
        folders.append((f"{_slug(name)}__eval{eid}", report["zip_bytes"]))

    per_agent, pooled = _pool(frames)
    rk = _ranking(pooled)
    comp = _comparison(pooled)
    per_agent_tbl = per_agent[["agent", "metric", "agent_variant", "value", "numerator", "denominator"]].reset_index(drop=True)
    names = [agents[a] for a in ids]
    combined = {"tables": {"Variant_Ranking": rk, "Comparison": comp, "Metrics_Long": pooled, "Per_Agent_Metrics": per_agent_tbl},
                "report_markdown": _markdown(names, [individual[a] for a in ids], rk, pooled, comp),
                "figures": _figures(rk, pooled)}
    return {"combined": combined, "individual": individual, "zip_bytes": _zip(combined, folders)}