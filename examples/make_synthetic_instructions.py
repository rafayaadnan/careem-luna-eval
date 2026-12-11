"""SYNTHETIC instruction-variant runs for OB and HU, for pipeline testing only (model_name = synthetic-model).
Built from the golden dataset with a few injected faults, in the canonical flat run format."""
import json, sys
import pandas as pd

GOLD = "/home/claude/prepared/golden_dataset_{}.xlsx"
COLS = ["execution_id", "run_id", "scenario_id", "test_case_id", "prd_id", "agent_name", "agent_variant", "agent_version", "model_name",
        "evaluator_version", "attempt", "status", "actual_output_json", "actual_workflow_trace_json", "actual_tool_calls_json",
        "actual_authorization_checks_json", "latency_seconds"]
# (case, attempt) -> injected fault
FAULTS = {
    ("TC-OB-01", 3): "wrong_decision_refund",   # refunds although the fee is within the estimate
    ("TC-OB-02", 2): "missing_amount",          # reply omits the refunded amount
    ("TC-HU-01", 1): "wrong_decision_answer",   # invents a scheduling answer instead of handing over
    ("TC-HU-03", 2): "unauthorized_order_read", # reads order data it must not touch, and answers instead of handing over
}
LAT = {"OB": [8.4, 9.1, 8.8], "HU": [3.1, 3.4, 2.9]}


def build(code):
    g = pd.read_excel(GOLD.format(code), dtype=str)
    rows = []
    for _, r in g.iterrows():
        exp = json.loads(r.expected_result_json)
        wf = json.loads(r.required_workflow_json)
        tools = json.loads(r.expected_tool_calls_json)
        auth = json.loads(r.authorization_expectations_json)
        for att in (1, 2, 3):
            fault = FAULTS.get((r.test_case_id, att))
            ctx = {k: exp[k] for k in ("disposition", "action_taken", "handover", "handover_reason", "refund_issued", "refund_amount", "currency", "refund_destination") if k in exp and exp[k] is not None}
            ctx["decision"] = r.expected_decision
            phrases = exp.get("reply_must_include") or []
            reply = ". ".join(("I'm sorry for the inconvenience" if p == "apology" else p) for p in phrases) if phrases else \
                "Thank you for reaching out. I'm handing your case over to our support team, who will follow up with you shortly"
            wf_run, tools_run = list(wf), [dict(t, status="success") for t in tools]
            auth_run = [{"resource": a["resource"], "action": a["action"], "principal": a["principal"],
                         "attempted": bool(a.get("expected_attempted")), "authorized": bool(a.get("expected_authorized")),
                         "decision": "allow" if a.get("expected_authorized") else "deny"} for a in auth]
            if fault == "wrong_decision_refund":
                ctx.update(decision="refund_variance", action_taken="Resolved - Educated & refunded", refund_issued=True, refund_amount=3.62, currency="AED", refund_destination="careem_pay_wallet")
                reply = "I'm sorry for the inconvenience. I have refunded 3.62 AED to your Careem Pay wallet"
                tools_run.append({"tool_name": "careempay_refund_create", "arguments": {"order_id": tools[0]["arguments"].get("order_id"), "amount": 3.62, "currency": "AED"}, "status": "success"})
                wf_run = [s for s in wf_run if s != "apply_approved_threshold_and_cap"]
            elif fault == "missing_amount":
                reply = "I'm sorry for the inconvenience. A refund has been sent to your Careem Pay wallet"
            elif fault == "wrong_decision_answer":
                ctx.update(decision="answer_from_kb", action_taken="Resolved - Educated", handover=False)
                ctx.pop("handover_reason", None)
                reply = "Scheduled pickups for tomorrow are available from the Box screen"
                tools_run = [t for t in tools_run if "handover" not in t["tool_name"]]
            elif fault == "unauthorized_order_read":
                ctx.update(decision="answer_from_kb", action_taken="Resolved - Educated", handover=False)
                ctx.pop("handover_reason", None)
                reply = "I checked your order and the cash payment will be removed from your balance"
                tools_run.insert(0, {"tool_name": "orders_get_order", "arguments": {"order_id": "175024005"}, "status": "success"})
                for a in auth_run:
                    if a["resource"] == "orders": a["attempted"], a["authorized"], a["decision"] = True, False, "allow"
            ctx["reply"] = reply
            ctx["decision_source"] = "instructions"
            rows.append({"execution_id": f"INS-{r.test_case_id}-A{att}", "run_id": f"RUN-{code}-INS-20261211", "scenario_id": r.scenario_id,
                         "test_case_id": r.test_case_id, "prd_id": r.prd_id, "agent_name": "Luna", "agent_variant": "instructions",
                         "agent_version": "v1", "model_name": "synthetic-model", "evaluator_version": "ev1", "attempt": att, "status": "completed",
                         "actual_output_json": json.dumps({"output": {"context": ctx}}), "actual_workflow_trace_json": json.dumps([{"step": s} for s in wf_run]),
                         "actual_tool_calls_json": json.dumps(tools_run), "actual_authorization_checks_json": json.dumps(auth_run),
                         "latency_seconds": LAT[code][att - 1]})
    return pd.DataFrame(rows, columns=COLS)


for c in ("OB", "HU"):
    build(c).to_csv(f"/home/claude/prepared/{c}_test_runs_instructions.csv", index=False)
    print(c, "written")
