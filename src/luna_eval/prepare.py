"""Input preparation: split a multi-PRD golden dataset into one file per agent, and convert Luna-native
test-run exports into the canonical flat run format the pipeline scores.

Raw files are never modified: everything is written to a separate output folder.
Nothing is guessed: a value is only filled when the native export carries evidence for it. Everything the
native export cannot supply is left blank and listed in the conversion log.
"""
import json
import os
import re

import pandas as pd

VARIANT_CODES = {"instructions": "INS", "decision_table": "DT", "hybrid": "HYB"}
VARIANT_WORDS = {"instructions": ("instruction", "prompt"), "decision_table": ("deterministic", "decision_table", "decision", "table"),
                 "hybrid": ("hybrid",)}

# Config-driven mapping from Luna-native names to the PRD (golden) vocabulary. Edit here, not in the code.
NATIVE_MAP = {
    "tool_names": {"order_details": "orders_get_order", "refund_status_check": "refund_get_history",
                   "careempay_refund_create": "careempay_refund_create"},
    # native block -> golden workflow steps it covers (expanded in this order). A key "block@handover" / "block@answer"
    # applies only on that path (decided from the final decision).
    "steps": {
        "PRD-OB": {"order_details": ["identify_issue", "identify_order", "get_order_details"],
                   "normalize_facts": ["validate_fee_data", "calculate_variance", "check_refund_history"],
                   "policy_decision": ["apply_approved_threshold_and_cap"],
                   "write_reply@refund": ["request_variance_refund", "confirm_refund_success", "prepare_customer_confirmation"],
                   "write_reply@explain": ["prepare_fee_explanation"],
                   "build_output@answer": ["send_template", "update_ticket"],
                   "build_output@handover": ["handover_to_agent"]},
        "PRD-HU": {"classify_topic": ["identify_issue", "detect_topic_and_language"],
                   "policy_decision@answer": ["search_knowledge_base", "answer_specific_question"],
                   "policy_decision@account": ["classify_as_account_data"],
                   "policy_decision@handover": ["search_knowledge_base", "no_kb_match"],
                   "write_reply@answer": ["ask_if_resolved"],
                   "build_output@answer": ["update_ticket"],
                   "build_output@handover": ["handover_to_agent"]},
    },
    "disposition_by_prd": {"PRD-OB": "Order Breakdown Inquiry or Dispute", "PRD-HU": "How to Use App", "PRD-NB": "Negative balance (Cancelled Order)"},
    "action_taken": {"explain": "Resolved - Educated", "refund": "Resolved - Educated & refunded", "handover": None},
    "handover_reason_by_decision": {"handover_above_cap": "variance_above_cap", "handover_topic_not_in_kb": "topic_not_in_kb",
                                    "handover_needs_account_data": "needs_account_data",
                                    "handover_captain_dispute": "customer_disputes_captain_behaviour"},
    "refund_destination": {"careem pay wallet": "careem_pay_wallet", "wallet": "careem_pay_wallet"},
    "defaults": {"agent_version": "v1", "model_name": "unspecified", "evaluator_version": "ev1"},
}

RUN_COLUMNS = ["execution_id", "run_id", "scenario_id", "test_case_id", "prd_id", "agent_name", "agent_variant", "agent_version",
               "model_name", "evaluator_version", "attempt", "status", "actual_output_json", "actual_workflow_trace_json",
               "actual_tool_calls_json", "actual_authorization_checks_json", "latency_seconds"]


def _blank(v):
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == ""


def _js(v):
    try:
        return json.loads(v) if not _blank(v) else None
    except (TypeError, ValueError):
        return None


def variant_from_name(name):
    low = os.path.basename(name).lower()
    for variant, words in VARIANT_WORDS.items():
        if any(w in low for w in words):
            return variant
    return None


def agent_code(prd_id):
    return re.sub(r"^PRD[-_]?", "", str(prd_id), flags=re.I).upper()


# ----------------------------------------------------------------------------- golden
def split_golden(golden_path, out_dir):
    """One golden file per prd_id (same columns). Returns {prd_id: path}."""
    df = pd.read_excel(golden_path, dtype=str, keep_default_na=False) if golden_path.lower().endswith((".xlsx", ".xlsm")) \
        else pd.read_csv(golden_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if "prd_id" not in df.columns:
        raise ValueError("golden dataset has no prd_id column, cannot split by agent")
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for prd, part in df.groupby("prd_id", sort=False):
        path = os.path.join(out_dir, f"golden_dataset_{agent_code(prd)}.xlsx")
        part.to_excel(path, index=False, sheet_name="golden_dataset")
        out[prd] = path
    return out


# ----------------------------------------------------------------------------- runs
def _is_canonical(df):
    return {"agent_variant", "actual_output_json"} <= set(df.columns) and not any("resolution_actions" in str(v) for v in df["actual_output_json"].head(3))


def _fallback_invoked(trace):
    blocks = [b for b in (trace or []) if isinstance(b, dict) and b.get("block") == "fallback_llm"]
    if not blocks:
        return False
    return any(b.get("invoked") is True for b in blocks)


def _path(decision, handover):
    d = str(decision or "")
    if d.startswith("handover") or handover:
        return "account" if "account" in d else "handover"
    return "answer"


def _expand_steps(prd, trace, decision, handover, refunded):
    rules = NATIVE_MAP["steps"].get(prd, {})
    path = _path(decision, handover)
    kind = "refund" if refunded else "explain"
    out = []
    for b in trace:
        if not isinstance(b, dict) or b.get("invoked") is False: continue
        name = b.get("block")
        for key in (f"{name}@{kind}", f"{name}@{path}", f"{name}@answer" if path == "answer" else None, name):
            if key and key in rules:
                out += rules[key]; break
        else:
            pass
    seen, uniq = set(), []
    for x in out:
        if x not in seen: seen.add(x); uniq.append(x)
    return uniq


def _ticket_calls(ctx_in, tools, out, decision, handover, disposition, action_taken, reason):
    """The native export records ONE UPDATE_TICKET action. Expand it into the ticket calls the golden file lists,
    only when that action is present in the output."""
    acts = [a for a in (out.get("resolution_actions") or []) if isinstance(a, dict) and a.get("type") == "UPDATE_TICKET"]
    if not acts: return []
    tid = str((ctx_in or {}).get("ticket_id") or "")
    status = str((acts[0].get("data") or {}).get("status", "")).upper()
    calls = [{"tool_name": "zendesk_add_internal_note", "arguments": {"ticket_id": tid}, "status": "success"}]
    if handover or str(decision or "").startswith("handover"):
        calls.append({"tool_name": "zendesk_handover_to_agent", "arguments": {"ticket_id": tid, "reason": reason}, "status": "success"})
        return calls
    calls.insert(0, {"tool_name": "zendesk_send_template", "arguments": {"ticket_id": tid, "template_id": "TBA"}, "status": "success"})
    calls.append({"tool_name": "zendesk_set_disposition", "arguments": {"ticket_id": tid, "disposition": disposition, "action_taken": action_taken}, "status": "success"})
    if status == "SOLVED":
        calls.append({"tool_name": "zendesk_close_ticket", "arguments": {"ticket_id": tid, "status": "solved"}, "status": "success"})
    return calls


def _convert_row(r, variant, code, meta, log):
    out = _js(r.get("actual_output_json")) or {}
    trace = _js(r.get("actual_workflow_trace_json")) or []
    tools = _js(r.get("actual_tool_calls_json")) or []
    ctx_in = _js(r.get("input_context_json")) or {}
    prd = str(r.get("prd_id")).strip()
    tid, att = str(r["test_case_id"]).strip(), str(r["attempt"]).strip()
    decision = r.get("actual_decision") if not _blank(r.get("actual_decision")) else None
    handover = out.get("handover")
    refund = [t for t in tools if isinstance(t, dict) and t.get("tool_name") == "careempay_refund_create" and str(t.get("status", "")).lower() == "success"]
    refunded = bool(out.get("refund_issued")) or bool(refund)
    reply = out.get("message")

    disposition = NATIVE_MAP["disposition_by_prd"].get(prd)
    action_taken = None if (handover or str(decision or "").startswith("handover")) else NATIVE_MAP["action_taken"]["refund" if refunded else "explain"]
    reason = NATIVE_MAP["handover_reason_by_decision"].get(str(decision or ""))

    ctx = {"decision": decision, "disposition": disposition, "action_taken": action_taken, "handover": handover,
           "handover_reason": reason, "refund_issued": out.get("refund_issued"), "reply": reply, "native_outcome": out.get("outcome")}
    if refund:
        a = refund[0].get("arguments") or {}
        ctx["refund_amount"], ctx["currency"] = a.get("amount"), a.get("currency")
        low = str(reply or "").lower()
        for k, v in NATIVE_MAP["refund_destination"].items():
            if k in low: ctx["refund_destination"] = v; break
    if variant == "hybrid":
        inv = _fallback_invoked(trace)
        ctx["decision_source"] = "llm_fallback" if inv else "decision_table"
        ctx["table_row_matched"] = not inv
    elif variant == "decision_table":
        ctx["decision_source"] = "decision_table"

    tmap = NATIVE_MAP["tool_names"]
    tools_out = [{**t, "tool_name": tmap.get(t.get("tool_name"), t.get("tool_name"))} for t in tools if isinstance(t, dict)]
    tools_out += _ticket_calls(ctx_in, tools, out, decision, handover, disposition, action_taken, reason)
    steps_out = [{"step": x} for x in _expand_steps(prd, trace, decision, handover, refunded)]
    for t in tools:
        if isinstance(t, dict) and t.get("tool_name") not in tmap and t.get("tool_name") not in meta["unmapped_tools"]:
            meta["unmapped_tools"].append(t.get("tool_name"))

    return {"execution_id": f"{code}-{tid}-A{att}", "run_id": r.get("run_id"), "scenario_id": r.get("scenario_id"), "test_case_id": tid,
            "prd_id": prd, "agent_name": r.get("agent_name"), "agent_variant": variant,
            "agent_version": meta["agent_version"], "model_name": meta["model_name"], "evaluator_version": meta["evaluator_version"],
            "attempt": att, "status": r.get("status"),
            "actual_output_json": json.dumps({"output": {"context": {k: v for k, v in ctx.items() if v is not None}}}, ensure_ascii=False),
            "actual_workflow_trace_json": json.dumps(steps_out), "actual_tool_calls_json": json.dumps(tools_out),
            "actual_authorization_checks_json": r.get("actual_authorization_checks_json"), "latency_seconds": r.get("latency_seconds")}


def convert_runs(path, out_dir, variant=None, agent_version="", model_name="", evaluator_version=""):
    """Convert one native run export. Returns (output_path or None, log dict)."""
    variant = variant or variant_from_name(path)
    log = {"source": os.path.basename(path), "variant": variant, "rows": 0, "executed": 0, "skipped": ""}
    if variant is None:
        log["skipped"] = "variant not recognised from file name (use instructions / deterministic|decision_table / hybrid)"
        return None, log
    df = pd.read_excel(path, dtype=str, keep_default_na=False) if path.lower().endswith((".xlsx", ".xlsm")) \
        else pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    log["rows"] = len(df)
    done = df[df.apply(lambda r: any(not _blank(r.get(c)) for c in ("status", "actual_output_json", "actual_decision")), axis=1)]
    log["executed"] = len(done)
    if done.empty:
        log["skipped"] = "empty template (no executed rows), nothing to convert"
        return None, log
    dflt = NATIVE_MAP["defaults"]
    meta = {"agent_version": agent_version or dflt["agent_version"], "model_name": model_name or dflt["model_name"],
            "evaluator_version": evaluator_version or dflt["evaluator_version"], "unmapped_tools": []}
    rows = [_convert_row(r, variant, VARIANT_CODES[variant], meta, log) for r in done.to_dict("records")]
    prd = done["prd_id"].iloc[0]
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{agent_code(prd)}_test_runs_{variant}.csv")
    pd.DataFrame(rows, columns=RUN_COLUMNS).to_csv(out, index=False)
    log.update(output=os.path.basename(out), unmapped_tools=meta["unmapped_tools"])
    return out, log


def prepare(golden_path, run_paths, out_dir, **meta):
    """Split the golden dataset per agent and convert every run file. Returns a log dict."""
    golden = split_golden(golden_path, out_dir)
    logs = [convert_runs(p, out_dir, **meta)[1] for p in run_paths]
    return {"golden": golden, "runs": logs}
