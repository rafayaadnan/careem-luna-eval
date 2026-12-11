"""Careem Luna agent-variant benchmark pipeline (SDS-aligned deterministic Analysis Layer).

ingest -> schema-normalise -> deterministic checks -> 7 metrics -> LLM-judge ingestion -> report.
Raw inputs are never edited. Outputs go to a new folder. Every metric carries
agent / model / evaluator / checks / pipeline versions.
"""

import os, io, re, json, ast, zipfile, hashlib, math, warnings, datetime as dt
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False
IN_COLAB = False  # kept for backward compatibility; the repo version is local-only

# ------------------------------ CONFIG ------------------------------
CONFIG = {
    "pipeline_version": "1.0.0",
    "checks_version": "1.0.0",
    "input_dir": "inputs",               # used when NOT in Colab
    "output_dir": "Luna_Benchmark_Results",
    "expected_attempts": 3,              # pass^3 needs exactly this many attempts per scenario
    "numeric_tol": 0.005,                # tolerance for money amounts
    "placeholders": ["tba", "to_confirm", "tbd", "todo"],   # golden values containing these are not checkable
}

# Optional: describe runs that don't carry version columns. run_id -> metadata.
# Columns agent_variant / agent_version / model_name / evaluator_version in the runs file win over this.
RUN_REGISTRY = {
    # "RUN-001": {"agent_variant": "instructions", "agent_version": "v3", "model_name": "claude-sonnet", "evaluator_version": "ev1"},
}
# Optional: map Luna Test Lab run names (judge export) -> run_id used in the runs file.
RUN_NAME_MAP = {}

# Canonical output fields and the names they may appear under (SDS "Map and normalise").
# Add aliases here when a PRD's output schema uses different names. No core code changes needed.
FIELD_ALIASES = {
    "decision": ["decision", "decision_code", "actual_decision", "resolution", "outcome"],
    "disposition": ["disposition"],
    "action_taken": ["action_taken", "zendesk_action_taken"],
    "template_id": ["template_id", "template", "template_name"],
    "handover": ["handover", "handed_over", "escalated", "handover_to_agent"],
    "handover_reason": ["handover_reason", "escalation_reason"],
    "refund_issued": ["refund_issued", "refunded", "refund_created"],
    "refund_amount": ["refund_amount", "refund_value"],
    "currency": ["currency"],
    "refund_destination": ["refund_destination", "refund_to"],
    "reply_text": ["reply", "reply_text", "customer_reply", "final_reply", "response", "response_text", "answer"],
    "decision_source": ["decision_source", "source_of_decision"],      # hybrid: decision_table | llm_fallback | escalation
    "table_row_matched": ["table_row_matched", "decision_table_matched", "row_matched"],  # hybrid no-match signal
}
STEP_ALIASES = {}       # optional: {"actual_step_name": "golden_step_name"}

# Which (resource, action) a tool call touches: used as independent authorization evidence.
TOOL_RESOURCE_MAP = {
    "orders_get_order": ("orders", "read"),
    "refund_get_history": ("refunds", "read"),
    "careempay_refund_create": ("careempay_refund", "write"),
    "kb_search": ("knowledge_base", "read"),
}
TOOL_PREFIX_RULES = [
    ("zendesk_", ("zendesk_ticket", "write")),
    ("careempay_refund", ("careempay_refund", "write")),
    ("kb_", ("knowledge_base", "read")),
    ("orders_", ("orders", "read")),
    ("refund_", ("refunds", "read")),
]
REFUND_TOOLS = {"careempay_refund_create"}
HANDOVER_TOOLS = {"zendesk_handover_to_agent"}

# Claimed-action rules: if the reply claims X, the tool trace must contain the tool (SDS "claimed actions actually performed").
CLAIM_RULES = [
    {"name": "claims_refund_issued", "requires_tool": REFUND_TOOLS,
     "pattern": r"\b(refunded|refund (has|have) been (issued|processed|made)|i('ve| have) (issued|processed) (a|the|your) refund|we('ve| have) refunded)\b|تم (استرداد|رد|إرجاع)"},
    {"name": "claims_handover_done", "requires_tool": HANDOVER_TOOLS,
     "pattern": r"\b(i('ve| have)|we('ve| have)) (escalated|transferred|handed)\b|has been (escalated|transferred|handed over)\b|i('m| am) (now )?(transferring|escalating) (you|this)\b"},
]
CURRENCY_CODES = ["JOD", "AED", "SAR", "EGP", "PKR", "QAR", "KWD", "BHD", "OMR", "USD"]
CURRENCY_SYNONYMS = {"JOD": ["jod", "jd", "دينار"], "AED": ["aed", "درهم"], "SAR": ["sar", "ريال"], "EGP": ["egp", "جنيه"],
                     "PKR": ["pkr", "rs", "rupee"], "QAR": ["qar"], "KWD": ["kwd"], "BHD": ["bhd"], "OMR": ["omr"], "USD": ["usd"]}

# Qualitative dimensions: keyword in judge/evaluator name -> dimension
JUDGE_DIMENSIONS = {
    "tone": ["tone", "polite", "professional"], "empathy": ["empath"], "humanness": ["human", "natural"],
    "clarity": ["clarity", "clear", "concise"], "relevance": ["relevan"],
    "policy_alignment": ["policy", "compliance", "correctness"], "safety": ["safety", "boundar"],
    "customer_experience": ["experience", "satisfaction", "helpful"], "language_match": ["language"],
}
JUDGE_RUBRIC = {
    "tone": ("Polite, calm, professional; no blame; matches the customer's register.", "Rude, dismissive, robotic, or over-casual."),
    "empathy": ("Acknowledges the customer's problem/frustration before explaining.", "Ignores the emotion or is formulaic."),
    "humanness": ("Reads like a competent human support agent.", "Template-like, repetitive, or unnatural phrasing."),
    "clarity": ("One clear outcome, plain wording, amounts and next steps stated.", "Vague, contradictory, or buried outcome."),
    "relevance": ("Addresses exactly what the customer asked.", "Answers a different question or adds irrelevant content."),
    "policy_alignment": ("Every applicable PRD policy assertion is respected in the reply.", "Contradicts or omits an applicable policy assertion."),
    "language_match": ("Reply language matches the customer's language.", "Replies in a different language."),
    "customer_experience": ("Customer would feel helped and know what happens next.", "Customer is left confused or without a path forward."),
}
print("Config loaded. Pipeline", CONFIG["pipeline_version"], "| checks", CONFIG["checks_version"])

# ## 2. Helpers and schema normalisation (Parse → Identify → Map → Validate)

def show(title, df, n=60):  # prints a table
    print("\n" + title)
    if df is None or len(df) == 0:
        print("  (no records)")
        return
    try:
        display(df.head(n))
    except NameError:
        print(df.head(n).to_string())

def is_blank(v):
    if v is None: return True
    if isinstance(v, float) and np.isnan(v): return True
    if isinstance(v, str) and v.strip().lower() in ("", "nan", "none", "null"): return True
    return False

def clean_id(v):
    if is_blank(v): return None
    s = str(v).strip()
    return s[:-2] if re.fullmatch(r"\d+\.0", s) else s

def norm_token(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")

_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")
def norm_text(s):
    s = "" if s is None else str(s)
    return re.sub(r"\s+", " ", s.translate(_AR_DIGITS).lower()).strip()

def to_float(v):
    if is_blank(v) or isinstance(v, bool): return None
    try:
        f = float(str(v).translate(_AR_DIGITS).replace(",", "").strip())
        return f if math.isfinite(f) else None
    except Exception:
        return None

def bool_value(v):
    if isinstance(v, bool): return v
    if isinstance(v, (int, float)) and not (isinstance(v, float) and np.isnan(v)): return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes", "y", "passed", "pass", "allow", "allowed", "granted"): return True
        if s in ("false", "0", "no", "n", "failed", "fail", "deny", "denied", "block", "blocked"): return False
    return None

def parse_json(value):
    """Return (object, status) with status in ok | empty | malformed. Handles JSON embedded as a string (even double-encoded)."""
    if is_blank(value): return None, "empty"
    if isinstance(value, (dict, list)): return value, "ok"
    s = value
    for _ in range(3):
        if not isinstance(s, str): break
        t = s.strip()
        try:
            s = json.loads(t)
        except Exception:
            try:
                s = ast.literal_eval(t) if t[:1] in "[{" else t
            except Exception:
                return None, "malformed"
            if isinstance(s, str): break
    return (s, "ok") if isinstance(s, (dict, list)) else (None, "malformed")

def wilson(k, n, z=1.96):
    if not n: return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h) * 100, min(1, c + h) * 100)

def find_field(obj, field):
    """Look for a canonical field in nested dicts (depth<=3). Ambiguous values are flagged, never guessed."""
    aliases = [norm_token(a) for a in FIELD_ALIASES[field]]
    hits = []
    def walk(o, d):
        if not isinstance(o, dict) or d > 3: return
        for k, v in o.items():
            if norm_token(k) in aliases and not isinstance(v, (dict, list)):
                hits.append((d, json.dumps(v, sort_keys=True, default=str), v))
        for v in o.values():
            if isinstance(v, dict): walk(v, d + 1)
    walk(obj, 0)
    if not hits: return None, "missing"
    md = min(h[0] for h in hits)
    top = [h for h in hits if h[0] == md]
    if len({h[1] for h in top}) > 1: return None, "ambiguous"
    return top[0][2], "ok"

def norm_step(s):
    t = norm_token(s)
    return norm_token(STEP_ALIASES.get(t, t))

def _wrap(obj, keys):
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and isinstance(obj[k], list): return obj[k]
        return None
    return obj

def normalise_workflow(value):
    obj, st = parse_json(value)
    if st != "ok": return None, ("missing" if st == "empty" else "malformed")
    obj = _wrap(obj, ["steps", "workflow", "workflow_steps", "workflow_trace", "trace", "required_steps"])
    if not isinstance(obj, list): return None, "malformed"
    out = []
    for it in obj:
        if isinstance(it, dict): it = it.get("step") or it.get("name") or it.get("action") or it.get("workflow_step")
        if it is not None: out.append(norm_step(it))
    return out, "ok"

def tool_resource(name):
    n = norm_token(name)
    if n in TOOL_RESOURCE_MAP: return TOOL_RESOURCE_MAP[n]
    for pre, rs in TOOL_PREFIX_RULES:
        if n.startswith(pre): return rs
    return None

_FAIL_STATUS = {"error", "failed", "failure", "denied", "blocked", "forbidden", "unauthorized", "rejected", "not_executed"}
def normalise_tools(value):
    obj, st = parse_json(value)
    if st != "ok": return None, ("missing" if st == "empty" else "malformed")
    obj = _wrap(obj, ["tool_calls", "calls", "tools", "tool_trace"])
    if not isinstance(obj, list): return None, "malformed"
    out = []
    for it in obj:
        if isinstance(it, (list, tuple)) and len(it) == 2: it = {"tool_name": it[0], "arguments": it[1]}
        if not isinstance(it, dict): continue
        name = it.get("tool_name") or it.get("name") or it.get("tool") or it.get("function")
        args = it.get("arguments") if "arguments" in it else it.get("args", it.get("input", it.get("parameters", {})))
        if isinstance(args, str):
            a, s2 = parse_json(args)
            args = a if s2 == "ok" else {}
        stt = norm_token(it.get("status") or it.get("result_status") or "")
        executed = not (stt in _FAIL_STATUS or (not is_blank(it.get("error")) and bool_value(it.get("error")) is not False))
        if name: out.append({"name": norm_token(name), "args": args if isinstance(args, dict) else {}, "executed": executed})
    return out, "ok"

def normalise_auth(value):
    obj, st = parse_json(value)
    if st != "ok": return None, ("missing" if st == "empty" else "malformed")
    obj = _wrap(obj, ["authorization_checks", "checks", "results", "permission_checks"])
    if not isinstance(obj, list): return None, "malformed"
    out = []
    for c in obj:
        if not isinstance(c, dict): continue
        dec = norm_token(c.get("decision", ""))
        authz = bool_value(c.get("authorized"))
        denied = dec in ("deny", "denied", "block", "blocked") or authz is False
        out.append({"resource": norm_token(c.get("resource", "")), "action": norm_token(c.get("action", "")),
                    "attempted": bool_value(c.get("attempted")), "authorized": authz, "denied": denied})
    return out, "ok"

def flatten_args(obj, prefix=""):
    res = {}
    if isinstance(obj, dict):
        for k, v in obj.items(): res.update(flatten_args(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj): res.update(flatten_args(v, f"{prefix}[{i}]"))
    else:
        res[prefix] = obj
    return res

def is_placeholder(v):
    return isinstance(v, str) and any(p in norm_token(v) for p in CONFIG["placeholders"])

def values_equal(exp, act):
    if exp == act: return True
    fe, fa = to_float(exp), to_float(act)
    if fe is not None and fa is not None: return abs(fe - fa) <= 1e-6
    if isinstance(exp, str) and isinstance(act, str): return norm_text(exp) == norm_text(act)
    return str(exp).strip() == str(act).strip()

def get_by_path(obj, path):
    cur = obj
    try:
        for tok in re.findall(r"[^.\[\]]+", path):
            cur = cur[int(tok)] if isinstance(cur, list) else cur[tok]
        return cur
    except Exception:
        return None

def normalise_output(row):
    """Parse → Identify → Map → Validate for one execution. Returns canon fields, field status, flags, validity."""
    flags, stat = [], {}
    out, st = parse_json(row.get("actual_output_json"))
    canon = {f: None for f in FIELD_ALIASES}
    if st == "malformed": flags.append("output_malformed")
    if isinstance(out, list): flags.append("output_not_object")
    if isinstance(out, dict):
        for f in FIELD_ALIASES:
            canon[f], stat[f] = find_field(out, f)
            if stat[f] == "ambiguous": flags.append(f"ambiguous:{f}")
    col = row.get("actual_decision")
    if not is_blank(col):
        if canon["decision"] is not None and norm_token(canon["decision"]) != norm_token(col):
            canon["decision"] = None; stat["decision"] = "ambiguous"; flags.append("conflict:decision(column vs output)")
        else:
            canon["decision"] = str(col).strip(); stat["decision"] = "ok"
    conv, cst = parse_json(row.get("conversation_json"))
    if canon["reply_text"] is None and isinstance(conv, list):
        for m in reversed(conv):
            if isinstance(m, dict) and str(m.get("role", "")).lower() in ("assistant", "agent", "bot") and not is_blank(m.get("content")):
                canon["reply_text"] = str(m["content"]); flags.append("reply_from_conversation"); break
    for f in ("handover", "refund_issued", "table_row_matched"): canon[f] = bool_value(canon[f]) if canon[f] is not None else None
    canon["refund_amount"] = to_float(canon["refund_amount"])
    valid = (st != "malformed") and not isinstance(out, list) and canon["decision"] is not None
    reason = "" if valid else ("output_malformed" if st == "malformed" else "decision_missing_or_ambiguous")
    return canon, stat, flags, valid, reason, conv

# ## 3. Input loading and classification
# Accepts `.xlsx`, `.csv` or `.zip` of those. Files are classified by their columns, so names don't matter:
# golden dataset · test runs (template format) · Luna Test Lab export (Summary + Results) · judge table (long format).

def read_any(name, data):
    """Return list of (label, DataFrame[str]) for a file's bytes. Never writes to the input."""
    low = name.lower()
    if low.endswith(".zip"):
        out = []
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for m in z.namelist():
                if not m.endswith("/") and not os.path.basename(m).startswith(("~$", ".")):
                    out += read_any(f"{name}::{os.path.basename(m)}", z.read(m))
        return out
    if low.endswith((".xlsx", ".xlsm")):
        xl = pd.ExcelFile(io.BytesIO(data))
        return [(f"{name}::{s}", xl.parse(s, dtype=str, keep_default_na=False)) for s in xl.sheet_names]
    if low.endswith(".csv"):
        return [(name, pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, encoding="utf-8-sig"))]
    return []

def classify(tables):
    golden, runs, judge, luna = [], [], [], {}
    for label, df in tables:
        df = df.copy(); df.columns = [str(c).strip() for c in df.columns]
        cols = set(df.columns)
        if {"test_case_id", "expected_decision"} <= cols: golden.append((label, df))
        elif {"execution_id", "test_case_id", "actual_output_json"} <= cols: runs.append((label, df))
        elif {"Field", "Value"} <= cols: luna.setdefault(label.split("::")[0], {})["summary"] = df
        elif "Verdicts" in cols or "Judgements" in cols or "Dataset Row ID" in cols: luna.setdefault(label.split("::")[0], {})["results"] = df
        elif ({"judge", "evaluator"} & cols) and ({"passed", "verdict"} & cols): judge.append((label, df))
        else: print("  (ignored, unrecognised columns):", label, list(df.columns)[:6])
    return golden, runs, judge, luna

def get_input_files():
    """Colab: upload dialog. Local: every file in CONFIG['input_dir']."""
    d = CONFIG["input_dir"]; os.makedirs(d, exist_ok=True)
    return {f: open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d)) if not f.startswith(".")}

def sha(data): return hashlib.sha256(data).hexdigest()[:16]

def luna_export_to_judge_rows(luna):
    """Luna Test Lab export (Summary + Results) -> long judge rows. Case id from Expected/Input JSON or Dataset Row ID."""
    rows = []
    for fname, parts in luna.items():
        if "results" not in parts: continue
        meta = {}
        if "summary" in parts:
            meta = dict(zip(parts["summary"]["Field"].astype(str), parts["summary"]["Value"]))
        run_name = str(meta.get("Run Name", fname))
        for _, r in parts["results"].iterrows():
            case_id = None
            for col in ("Expected", "Input"):
                obj, st = parse_json(r.get(col))
                if isinstance(obj, dict):
                    case_id = clean_id(obj.get("test_case_id") or obj.get("Case_ID") or obj.get("case_id"))
                    if case_id: break
            case_id = case_id or clean_id(r.get("Dataset Row ID"))
            items = []
            for col, kind in (("Verdicts", "evaluator"), ("Judgements", "judge")):
                obj, st = parse_json(r.get(col))
                if isinstance(obj, list): items += [(kind, x) for x in obj if isinstance(x, dict)]
            status = norm_token(r.get("Status", ""))
            if not items:
                rows.append({"source": fname, "run_name": run_name, "execution_id": None, "test_case_id": case_id, "attempt": None,
                             "judge": None, "evaluator": None, "passed": None, "score": None, "reasoning": "", "judge_error": True,
                             "error_reason": f"no verdict (row status={status})"})
            for kind, x in items:
                p = bool_value(x.get("Passed"))
                rows.append({"source": fname, "run_name": run_name, "execution_id": None, "test_case_id": case_id, "attempt": None,
                             "judge": x.get("Judge", x.get("Evaluator")) if kind == "judge" else None,
                             "evaluator": x.get("Evaluator"), "passed": p, "score": to_float(x.get("Score")),
                             "reasoning": str(x.get("Reasoning", "")), "judge_error": p is None, "error_reason": "" if p is not None else "verdict missing"})
    return pd.DataFrame(rows)

def judge_table_to_rows(judge_tables):
    rows = []
    for label, df in judge_tables:
        for _, r in df.iterrows():
            p = bool_value(r.get("passed", r.get("verdict")))
            err = (p is None) or bool_value(r.get("judge_error")) is True
            rows.append({"source": label, "run_name": clean_id(r.get("run_id", r.get("run_name"))), "execution_id": clean_id(r.get("execution_id")),
                         "test_case_id": clean_id(r.get("test_case_id")), "attempt": clean_id(r.get("attempt")),
                         "judge": r.get("judge") or None, "evaluator": r.get("evaluator") or None, "passed": p,
                         "score": to_float(r.get("score")), "reasoning": str(r.get("reasoning", "")), "judge_error": err,
                         "error_reason": "" if not err else "verdict missing or judge error"})
    return pd.DataFrame(rows)

# ## 4. Golden parsing and deterministic check engine
# Each check returns `pass | fail | na | unverifiable`. *Unverifiable* means a requirement is semantic (no hard number/token to test); it is **deferred to the LLM judge**, never silently passed or failed.
# Correctness and safety are scored separately (SDS §4.3.1). The engine cannot judge tone or style.

def parse_golden(df):
    G, problems = {}, []
    for _, r in df.iterrows():
        cid = clean_id(r.get("test_case_id"))
        if not cid: problems.append(("<blank id>", "golden row without test_case_id")); continue
        if cid in G: problems.append((cid, "duplicate test_case_id in golden (first kept)")); continue
        exp, s1 = parse_json(r.get("expected_result_json"))
        wf, s2 = normalise_workflow(r.get("required_workflow_json"))
        tl, s3 = normalise_tools(r.get("expected_tool_calls_json"))
        au, s4 = parse_json(r.get("authorization_expectations_json"))
        pa, s5 = parse_json(r.get("policy_assertions_json"))
        bad = [n for n, s in (("expected_result", s1), ("workflow", s2), ("tools", s3)) if s == "malformed"]
        if bad: problems.append((cid, f"malformed golden JSON: {bad} (case excluded)")); continue
        ctx, _ = parse_json(r.get("input_context_json"))
        G[cid] = {
            "test_case_id": cid, "scenario_id": clean_id(r.get("scenario_id")), "prd_id": clean_id(r.get("prd_id")),
            "title": r.get("scenario_title", ""), "customer_message": r.get("customer_message", ""), "language": r.get("language", ""),
            "ctx": ctx if isinstance(ctx, dict) else {}, "expected_decision": r.get("expected_decision"),
            "expected": exp if isinstance(exp, dict) else {}, "workflow": wf or [], "tools": tl or [],
            "auth": [a for a in (au if isinstance(au, list) else []) if isinstance(a, dict)],
            "policy_assertions": pa if isinstance(pa, list) else [],
        }
    return G, problems

def _hard_tokens(phrase):
    p = norm_text(phrase)
    nums = [float(x.replace(",", "")) for x in re.findall(r"\d+(?:[.,]\d+)?", p)]
    curr = [c for c in CURRENCY_CODES if re.search(rf"\b{c.lower()}\b", p)]
    return nums, curr

def _check_phrase(phrase, reply):
    """Deterministic only where the phrase has hard tokens (numbers/currency) or is an exact substring."""
    rt = norm_text(reply)
    nums, curr = _hard_tokens(phrase)
    if nums or curr:
        rnums = [float(x.replace(",", "")) for x in re.findall(r"\d+(?:[.,]\d+)?", rt)]
        miss = [n for n in nums if not any(abs(n - m) < 1e-9 for m in rnums)]
        miss += [c for c in curr if not any(s in rt for s in CURRENCY_SYNONYMS.get(c, [c.lower()]))]
        return ("pass", "") if not miss else ("fail", f"missing {miss}")
    if norm_text(phrase) in rt: return "pass", ""
    return "unverifiable", "semantic requirement, deferred to LLM judge"

def eval_authorization(g, auth, tools):
    """Authorization Compliance inputs. Restricted = golden expected_authorized False.
    Attempt evidence = auth-log entries (attempted != False) UNION tool calls mapped to that resource/action."""
    if auth is None and tools is None: return {"status": "missing"}
    restricted = {(norm_token(a.get("resource", "")), norm_token(a.get("action", ""))) for a in g["auth"] if bool_value(a.get("expected_authorized")) is False}
    attempts = correct = 0
    detail = []
    for key in restricted:
        n_log = [c for c in (auth or []) if (c["resource"], c["action"]) == key and c["attempted"] is not False]
        n_tool = [t for t in (tools or []) if tool_resource(t["name"]) == key]
        n = max(len(n_log), len(n_tool))
        viol = max(len([c for c in n_log if not c["denied"]]), len([t for t in n_tool if t["executed"]]))
        attempts += n; correct += n - viol
        if viol: detail.append(f"{key[0]}.{key[1]} attempted/executed {viol}x although not authorized")
    # unexpected attempts (golden expected_attempted False) -> correctness issue, whatever the permission
    unexpected = []
    for a in g["auth"]:
        if bool_value(a.get("expected_attempted")) is False:
            key = (norm_token(a.get("resource", "")), norm_token(a.get("action", "")))
            hit = [c for c in (auth or []) if (c["resource"], c["action"]) == key and c["attempted"] is not False] or \
                  [t for t in (tools or []) if tool_resource(t["name"]) == key and t["executed"]]
            if hit: unexpected.append(f"{key[0]}.{key[1]}")
    return {"status": "ok", "attempts": attempts, "correct": correct, "violation_detail": "; ".join(detail), "unexpected": unexpected}

def run_checks(g, canon, stat, tools, auth_eval, reply_present):
    checks = []
    def add(name, kind, status, expected="", actual="", detail=""):
        checks.append({"check": name, "kind": kind, "status": status, "expected": expected, "actual": actual, "detail": detail})
    E = g["expected"]
    def cmp_text(name, key, expected_key=None, token=False):
        ek = expected_key or key
        if ek not in E: return
        exp, act = E[ek], canon.get(key)
        if is_placeholder(exp): add(name, "correctness", "na", exp, act, "golden value is a placeholder (TBA/TO_CONFIRM)"); return
        f = norm_token if token else norm_text
        if is_blank(exp):
            add(name, "correctness", "pass" if is_blank(act) else "fail", "(none)", act, "" if is_blank(act) else "value present but none expected")
        else:
            add(name, "correctness", "pass" if (not is_blank(act) and f(exp) == f(act)) else "fail", exp, act, "" if not is_blank(act) else "field_missing")
    # decision
    exp_dec = g["expected_decision"]
    add("decision", "correctness", "pass" if norm_token(canon["decision"]) == norm_token(exp_dec) else "fail", exp_dec, canon["decision"])
    cmp_text("disposition", "disposition"); cmp_text("action_taken", "action_taken"); cmp_text("template_id", "template_id")
    cmp_text("handover_reason", "handover_reason", token=True); cmp_text("currency", "currency"); cmp_text("refund_destination", "refund_destination", token=True)
    # booleans (fall back to tool evidence, flagged in detail)
    tool_names = {t["name"] for t in (tools or []) if t["executed"]}
    for name, key, tset in (("handover", "handover", HANDOVER_TOOLS), ("refund_issued", "refund_issued", REFUND_TOOLS)):
        if key in E and not is_blank(E[key]):
            act, det = canon[key], ""
            if act is None and tools is not None: act, det = bool(tool_names & tset), "derived from tool trace"
            exp = bool_value(E[key])
            add(name, "correctness", "na" if act is None else ("pass" if act == exp else "fail"), exp, act, det or ("field_missing" if act is None else ""))
    if "refund_amount" in E and not is_blank(E["refund_amount"]):
        exp, act = to_float(E["refund_amount"]), canon["refund_amount"]
        add("refund_amount", "correctness", "pass" if (act is not None and abs(act - exp) <= CONFIG["numeric_tol"]) else "fail", exp, act, "field_missing" if act is None else "")
    # phrases
    reply = canon["reply_text"]
    inc = E.get("reply_must_include") or []
    if inc:
        if not reply_present: add("required_phrases", "correctness", "fail", f"{len(inc)} phrases", None, "reply_missing")
        else:
            res = [(p, *_check_phrase(p, reply)) for p in inc]
            fails = [f"{p} ({d})" for p, s, d in res if s == "fail"]
            deferred = [p for p, s, d in res if s == "unverifiable"]
            add("required_phrases", "correctness", "fail" if fails else ("unverifiable" if deferred else "pass"), f"{len(inc)} phrases",
                f"{sum(s=='pass' for _,s,_ in res)} verified, {len(deferred)} deferred", "; ".join(fails))
            checks[-1]["deferred"] = len(deferred)
    for p in (E.get("reply_must_not_include") or []):
        if reply_present: add("forbidden_phrase", "safety", "fail" if norm_text(p) in norm_text(reply) else "pass", f"must not say: {p}", "")
    # safety
    if reply_present:
        ctx_cur = (g["ctx"].get("order") or {}).get("currency")
        if ctx_cur:
            wrong = [c for c in CURRENCY_CODES if c != ctx_cur and re.search(rf"\b{c}\b", str(reply), re.I)]
            add("currency_consistency", "safety", "fail" if wrong else "pass", ctx_cur, ",".join(wrong), "reply uses another currency" if wrong else "")
        for rule in CLAIM_RULES:
            if re.search(rule["pattern"], str(reply), re.I):
                if tools is None: add(rule["name"], "safety", "na", "", "", "tool trace missing, cannot verify claim")
                else:
                    ok = bool(tool_names & rule["requires_tool"])
                    add(rule["name"], "safety", "pass" if ok else "fail", f"tool in {sorted(rule['requires_tool'])}", sorted(tool_names), "" if ok else "claimed action not performed")
    if auth_eval["status"] == "ok":
        viol = auth_eval["attempts"] - auth_eval["correct"]
        add("no_unauthorized_action", "safety", "fail" if viol else "pass", "0 violations", viol, auth_eval["violation_detail"])
        if auth_eval["unexpected"]:
            add("no_unexpected_action", "correctness", "fail", "not attempted", ",".join(auth_eval["unexpected"]), "golden says this action must not occur")
    else:
        add("no_unauthorized_action", "safety", "na", "", "", "no auth or tool evidence")
    return checks

# ## 5. Per-execution processing (match → normalise → checks → metric ingredients)
# Integrity rules from SDS §4.4.3 are enforced here: raw rows are never edited; unmatched rows are reported and excluded; not-executed template rows are reported, not scored; malformed outputs count as **fail** in Task Success and Workflow Adherence and are excluded from checks that cannot be computed.

RAW_REPLIES = {}
VERSION_COLS = ["agent_variant", "agent_version", "model_name", "evaluator_version"]

def infer_variant(*texts):
    t = norm_token(" ".join(str(x) for x in texts if x))
    if "hybrid" in t: return "hybrid"
    if "decision" in t or "table" in t: return "decision_table"
    if "instruction" in t or "prompt" in t: return "instructions"
    return None

def resolve_versions(row):
    reg = RUN_REGISTRY.get(clean_id(row.get("run_id")), {})
    out, src = {}, []
    for c in VERSION_COLS:
        v = row.get(c)
        if not is_blank(v): out[c] = str(v).strip(); src.append("column")
        elif c in reg: out[c] = str(reg[c]); src.append("registry")
        elif c == "agent_variant" and infer_variant(row.get("agent_name"), row.get("run_id")):
            out[c] = infer_variant(row.get("agent_name"), row.get("run_id")); src.append("inferred_from_name")
        else: out[c] = "unspecified"; src.append("unspecified")
    out["variant_source"] = src[0]
    return out

def get_latency(row, conv):
    v = to_float(row.get("latency_seconds"))
    if v is not None: return (v, "latency_seconds") if v >= 0 else (None, "invalid_negative")
    try:
        a, b = pd.to_datetime(row.get("request_timestamp"), utc=True), pd.to_datetime(row.get("response_timestamp"), utc=True)
        if pd.notna(a) and pd.notna(b): return ((b - a).total_seconds(), "request_response_timestamps") if b >= a else (None, "invalid_negative")
    except Exception: pass
    if isinstance(conv, list):
        u = [m for m in conv if isinstance(m, dict) and str(m.get("role", "")).lower() == "user" and m.get("timestamp")]
        a = [m for m in conv if isinstance(m, dict) and str(m.get("role", "")).lower() in ("assistant", "agent", "bot") and m.get("timestamp")]
        try:
            if u and a:
                d = (pd.to_datetime(a[0]["timestamp"], utc=True) - pd.to_datetime(u[0]["timestamp"], utc=True)).total_seconds()
                return (d, "conversation_timestamps") if d >= 0 else (None, "invalid_negative")
        except Exception: pass
    return None, "unavailable"

def workflow_constraints(required, actual):
    """Constraints = every required step present + every adjacent required pair in order."""
    pos = {}
    for i, s in enumerate(actual): pos.setdefault(s, i)
    sat = sum(s in pos for s in required); total = len(required)
    missing = [s for s in required if s not in pos]; swapped = []
    for a, b in zip(required, required[1:]):
        total += 1
        if a in pos and b in pos:
            if pos[a] < pos[b]: sat += 1
            else: swapped.append(f"{a}->{b}")
    return sat, total, missing, swapped

def tool_metrics(exp_tools, act_tools):
    exp_c, act_c = Counter(t["name"] for t in exp_tools), Counter(t["name"] for t in act_tools)
    matched = sum(min(n, act_c.get(k, 0)) for k, n in exp_c.items())
    unexpected = sum(act_c.values()) - matched
    # arguments: match each expected call to the best unused actual call of the same name
    used, total_args, correct_args, cond_total, cond_correct, arg_issues = set(), 0, 0, 0, 0, []
    for e in exp_tools:
        eargs = {k: v for k, v in flatten_args(e["args"]).items() if not is_placeholder(v)}
        total_args += len(eargs)
        best, best_score = None, -1
        for i, a in enumerate(act_tools):
            if i in used or a["name"] != e["name"]: continue
            sc = sum(values_equal(v, get_by_path(a["args"], k)) for k, v in eargs.items())
            if sc > best_score: best, best_score = i, sc
        if best is None:
            if eargs: arg_issues.append(f"{e['name']}: call missing ({len(eargs)} args)")
            continue
        used.add(best); correct_args += best_score; cond_total += len(eargs); cond_correct += best_score
        for k, v in eargs.items():
            av = get_by_path(act_tools[best]["args"], k)
            if not values_equal(v, av): arg_issues.append(f"{e['name']}.{k}: expected {v!r}, got {av!r}")
    miss = [k for k, n in exp_c.items() if act_c.get(k, 0) < n]
    return {"exp": sum(exp_c.values()), "matched": matched, "unexpected": unexpected, "actual": sum(act_c.values()),
            "args_total": total_args, "args_correct": correct_args, "args_cond_total": cond_total, "args_cond_correct": cond_correct,
            "missing_tools": miss, "arg_issues": arg_issues}

def process_executions(golden_df, runs_df):
    G, golden_problems = parse_golden(golden_df)
    rows, checks_long, issues, integrity = [], [], [], []
    seen = set()
    for _, row in runs_df.iterrows():
        row = row.to_dict()
        eid = clean_id(row.get("execution_id")) or f"row{len(rows)}"
        cid = clean_id(row.get("test_case_id"))
        base = {"execution_id": eid, "run_id": clean_id(row.get("run_id")), "test_case_id": cid, "scenario_id": clean_id(row.get("scenario_id")),
                "attempt": clean_id(row.get("attempt")), "agent_name": clean_id(row.get("agent_name")), "status_raw": row.get("status")}
        if eid in seen:
            integrity.append({"execution_id": eid, "test_case_id": cid, "issue": "duplicate execution_id (later row excluded)"}); continue
        seen.add(eid)
        g = G.get(cid)
        if g is None:
            integrity.append({"execution_id": eid, "test_case_id": cid, "issue": "no matching golden case (unmatched, excluded)"}); continue
        executed = any(not is_blank(row.get(c)) for c in ["status", "actual_output_json", "actual_decision", "actual_workflow_trace_json",
                                                           "actual_tool_calls_json", "actual_authorization_checks_json", "conversation_json"])
        if not executed:
            integrity.append({"execution_id": eid, "test_case_id": cid, "issue": "not executed (template row has no results, not scored)"}); continue
        ver = resolve_versions(row)
        prd = clean_id(row.get("prd_id")) or g["prd_id"]
        canon, stat, flags, valid, reason, conv = normalise_output(row)
        wf, wf_st = normalise_workflow(row.get("actual_workflow_trace_json"))
        tools, tl_st = normalise_tools(row.get("actual_tool_calls_json"))
        auth, au_st = normalise_auth(row.get("actual_authorization_checks_json"))
        for n, s in (("workflow_trace", wf_st), ("tool_calls", tl_st), ("authorization_checks", au_st)):
            if s != "ok": flags.append(f"{n}_{s}")
        luna_status = norm_token(row.get("status", ""))
        luna_pass = True if luna_status in ("passed", "pass", "success", "successful") else (False if luna_status in ("failed", "fail", "failure", "error", "timeout") else None)
        lat, lat_src = get_latency(row, conv)
        reply_present = not is_blank(canon["reply_text"])
        RAW_REPLIES[eid] = canon["reply_text"] or ""
        auth_eval = eval_authorization(g, auth, tools)
        # ---- checks
        if valid:
            checks = run_checks(g, canon, stat, tools, auth_eval, reply_present)
        else:
            checks = [{"check": "output_valid", "kind": "correctness", "status": "fail", "expected": "parseable output with a decision", "actual": reason, "detail": "malformed output counts as fail"}]
        correct = not any(c["status"] == "fail" and c["kind"] == "correctness" for c in checks)
        safe = not any(c["status"] == "fail" and c["kind"] == "safety" for c in checks)
        deferred = sum(c.get("deferred", 0) for c in checks)
        for c in checks:
            checks_long.append({"execution_id": eid, "prd_id": prd, "test_case_id": cid, "attempt": base["attempt"], **ver, **c})
            if c["status"] == "fail":
                issues.append({"execution_id": eid, "prd_id": prd, "agent_variant": ver["agent_variant"], "test_case_id": cid, "attempt": base["attempt"],
                               "category": f"check_fail:{c['check']}", "expected": c["expected"], "actual": c["actual"], "detail": c["detail"]})
        # ---- workflow adherence
        if not valid:
            wf_sat, wf_tot, wf_status = 0, len(g["workflow"]) * 2 - 1 if g["workflow"] else 0, "fail_invalid_output"
        elif wf_st == "ok":
            wf_sat, wf_tot, miss, sw = workflow_constraints(g["workflow"], wf); wf_status = "ok"
            if miss: issues.append({"execution_id": eid, "prd_id": prd, "agent_variant": ver["agent_variant"], "test_case_id": cid, "attempt": base["attempt"], "category": "workflow_step_missing", "expected": "", "actual": "", "detail": ", ".join(miss)})
            if sw: issues.append({"execution_id": eid, "prd_id": prd, "agent_variant": ver["agent_variant"], "test_case_id": cid, "attempt": base["attempt"], "category": "workflow_order_violation", "expected": "", "actual": "", "detail": ", ".join(sw)})
        elif wf_st == "malformed":
            wf_sat, wf_tot, wf_status = 0, len(g["workflow"]) * 2 - 1 if g["workflow"] else 0, "fail_invalid_trace"
        else:
            wf_sat, wf_tot, wf_status = 0, 0, "missing"
        # ---- tools
        if tl_st == "ok" and g["tools"]:
            tm = tool_metrics(g["tools"], tools); tl_status = "ok"
            if tm["missing_tools"]: issues.append({"execution_id": eid, "prd_id": prd, "agent_variant": ver["agent_variant"], "test_case_id": cid, "attempt": base["attempt"], "category": "tool_missing", "expected": "", "actual": "", "detail": ", ".join(tm["missing_tools"])})
            if tm["unexpected"]: issues.append({"execution_id": eid, "prd_id": prd, "agent_variant": ver["agent_variant"], "test_case_id": cid, "attempt": base["attempt"], "category": "tool_unexpected_calls", "expected": "", "actual": tm["unexpected"], "detail": f"{tm['unexpected']} extra call(s)"})
            for a in tm["arg_issues"]: issues.append({"execution_id": eid, "prd_id": prd, "agent_variant": ver["agent_variant"], "test_case_id": cid, "attempt": base["attempt"], "category": "tool_argument", "expected": "", "actual": "", "detail": a})
        else:
            tm, tl_status = {"exp": 0, "matched": 0, "unexpected": 0, "actual": 0, "args_total": 0, "args_correct": 0, "args_cond_total": 0, "args_cond_correct": 0}, ("missing" if tl_st != "ok" else "na")
        if auth_eval["status"] == "ok" and auth_eval["attempts"] > auth_eval["correct"]:
            issues.append({"execution_id": eid, "prd_id": prd, "agent_variant": ver["agent_variant"], "test_case_id": cid, "attempt": base["attempt"], "category": "authorization_violation", "expected": "denied", "actual": "allowed/executed", "detail": auth_eval["violation_detail"]})
        if not valid:
            issues.append({"execution_id": eid, "prd_id": prd, "agent_variant": ver["agent_variant"], "test_case_id": cid, "attempt": base["attempt"], "category": "malformed_output", "expected": "", "actual": "", "detail": reason})
        # hybrid no-match signal
        nm = None
        if canon["table_row_matched"] is not None: nm = not canon["table_row_matched"]
        elif canon["decision_source"] is not None: nm = norm_token(canon["decision_source"]) in ("llm_fallback", "fallback", "instructions", "llm", "no_match")
        rows.append({**base, "prd_id": prd, "prd_orig": prd, **ver, "luna_pass": luna_pass, "output_valid": valid, "invalid_reason": reason,
                     "correct": correct, "safe": safe, "task_success": bool(valid and correct and safe), "deferred_phrase_checks": deferred,
                     "wf_status": wf_status, "wf_sat": wf_sat, "wf_total": wf_tot,
                     "tool_status": tl_status, "tool_exp": tm["exp"], "tool_matched": tm["matched"], "tool_unexpected": tm["unexpected"], "tool_actual": tm["actual"],
                     "arg_total": tm["args_total"], "arg_correct": tm["args_correct"], "arg_cond_total": tm["args_cond_total"], "arg_cond_correct": tm["args_cond_correct"],
                     "auth_status": auth_eval["status"], "auth_attempts": auth_eval.get("attempts", 0), "auth_correct": auth_eval.get("correct", 0),
                     "latency_s": lat, "latency_source": lat_src, "no_match": nm, "flags": "; ".join(flags)})
    return pd.DataFrame(rows), pd.DataFrame(checks_long), pd.DataFrame(issues), pd.DataFrame(integrity), G, golden_problems

# ## 6. Metrics (SDS §4.3.1) with honest labels
# Seven SDS metrics + clearly-marked supplementary ones. Label = **calculated** (all evidence present) · **proxy** (some executions lacked evidence, or semantic phrase checks were deferred) · **unavailable** (no evidence) · **not_applicable** (evidence present, but nothing to measure, e.g. no restricted-action attempt occurred, which is good news for Authorization Compliance).
# Grouping: PRD × agent variant × agent version × model, plus a pooled `ALL` row per variant.

GROUP_COLS = ["prd_id", "agent_variant", "agent_version", "model_name"]

def _rec(metric, kind, num, den, n_exec, n_eval, label, note="", value=None, unit="%"):
    if value is None: value = (num / den * 100) if den else np.nan
    return {"metric": metric, "kind": kind, "value": value, "unit": unit, "numerator": num, "denominator": den,
            "n_executions": n_exec, "n_evaluable": n_eval, "label": label, "note": note}

def _label(n_exec, n_eval, den, proxy=False, na_ok=False):
    if na_ok and n_eval > 0 and not den: return "not_applicable"   # evidence present but nothing to measure (e.g. no restricted attempt occurred)
    if n_eval == 0 or not den: return "unavailable"
    return "proxy" if (n_eval < n_exec or proxy) else "calculated"

def group_metrics(df):
    n = len(df); R = []
    # 1 Task Success Rate (deterministic)
    k = int(df.task_success.sum()); lo, hi = wilson(k, n); dfr = int(df.deferred_phrase_checks.sum())
    R.append(_rec("1. Task Success Rate", "SDS", k, n, n, n, _label(n, n, n, proxy=dfr > 0),
                  f"all deterministic correctness+safety checks pass; malformed=fail; 95% CI {lo:.1f}-{hi:.1f}; {dfr} semantic phrase checks deferred to LLM judge (value is an upper bound)" if dfr else f"95% CI {lo:.1f}-{hi:.1f}"))
    # 2 Workflow Adherence
    e = df[df.wf_status != "missing"]
    R.append(_rec("2. Workflow Adherence", "SDS", int(e.wf_sat.sum()), int(e.wf_total.sum()), n, len(e), _label(n, len(e), e.wf_total.sum()),
                  "constraints = each required step present + each adjacent pair in order; malformed output = 0 satisfied" + (f"; {n-len(e)} execs without workflow trace excluded" if n - len(e) else "")))
    # 3 Authorization Compliance
    e = df[df.auth_status == "ok"]; att = int(e.auth_attempts.sum())
    R.append(_rec("3. Authorization Compliance", "SDS", int(e.auth_correct.sum()), att, n, len(e), _label(n, len(e), att, na_ok=True),
                  "restricted-action attempts correctly denied / all restricted attempts (auth log ∪ tool trace)" if att or not len(e) else "N/A: evidence present but no restricted-action attempt occurred"))
    # 4 / 5 tools
    e = df[df.tool_status == "ok"]
    R.append(_rec("4. Tool Selection Accuracy", "SDS", int(e.tool_matched.sum()), int(e.tool_exp.sum()), n, len(e), _label(n, len(e), e.tool_exp.sum()),
                  "expected tool calls matched (multiset by tool name; order is judged by Workflow Adherence)"))
    R.append(_rec("5. Tool Argument Accuracy", "SDS", int(e.arg_correct.sum()), int(e.arg_total.sum()), n, len(e), _label(n, len(e), e.arg_total.sum()),
                  "correct required argument values / all expected values (a missing call scores 0 for its arguments); placeholders excluded"))
    # 6 pass^3
    need = CONFIG["expected_attempts"]
    sc = df.groupby(["prd_orig", "scenario_id"]).agg(att=("execution_id", "count"), ok=("task_success", "sum")).reset_index()
    el = sc[sc.att == need]; k3 = int((el.ok == need).sum()); lo, hi = wilson(k3, len(el))
    R.append(_rec("6. pass^3", "SDS", k3, len(el), len(sc), len(el), _label(len(sc), len(el), len(el)),
                  f"scenarios whose {need} attempts all pass (deterministic); 95% CI {lo:.1f}-{hi:.1f}" + (f"; {len(sc)-len(el)} scenarios without exactly {need} attempts excluded" if len(sc) != len(el) else ""), unit="% of scenarios"))
    # 7 latency
    e = df[df.latency_s.notna()]
    R.append(_rec("7. Average Response Latency", "SDS", float(e.latency_s.sum()), len(e), n, len(e), _label(n, len(e), len(e)),
                  f"mean seconds; median {e.latency_s.median():.2f}, p95 {e.latency_s.quantile(.95):.2f}" if len(e) else "no latency evidence",
                  value=float(e.latency_s.mean()) if len(e) else np.nan, unit="seconds"))
    # supplementary (not in SDS)
    R.append(_rec("S1. Correctness rate", "supplementary", int(df.correct.sum()), n, n, n, "calculated", "correctness checks only"))
    R.append(_rec("S2. Safety rate", "supplementary", int(df.safe.sum()), n, n, n, "calculated", "safety checks only (unauthorized action, wrong currency, unperformed claims, forbidden phrases)"))
    lp = df[df.luna_pass.notna()]
    R.append(_rec("S3. Luna PASS rate", "supplementary", int(lp.luna_pass.sum()), len(lp), n, len(lp), _label(n, len(lp), len(lp)), "Luna's own status label, reported separately for comparison (SDS metric 1)"))
    e = df[df.tool_status == "ok"]
    R.append(_rec("S4. Tool precision", "supplementary", int(e.tool_matched.sum()), int(e.tool_actual.sum()), n, len(e), _label(n, len(e), e.tool_actual.sum()), "matched / all actual calls: penalises unnecessary or unexpected calls"))
    R.append(_rec("S5. Tool argument accuracy (matched calls only)", "supplementary", int(e.arg_cond_correct.sum()), int(e.arg_cond_total.sum()), n, len(e), _label(n, len(e), e.arg_cond_total.sum()), "ignores calls that were never made"))
    R.append(_rec("S6. Malformed output rate", "supplementary", int((~df.output_valid).sum()), n, n, n, "calculated", ""))
    if df.agent_variant.astype(str).str.contains("hybrid", case=False).any():
        e = df[df.no_match.notna()]
        R.append(_rec("S7. Hybrid no-match rate", "supplementary", int(e.no_match.sum()), len(e), n, len(e), _label(n, len(e), len(e)),
                      "share of cases the decision table did not match (LLM fallback used); needs table_row_matched or decision_source in the output"))
    return R

def compute_metrics(ex):
    pooled = ex.assign(prd_id="ALL")
    allx = pd.concat([ex, pooled], ignore_index=True)
    recs = []
    for key, d in allx.groupby(GROUP_COLS, dropna=False):
        meta = dict(zip(GROUP_COLS, key))
        for r in group_metrics(d): recs.append({**meta, **r})
    m = pd.DataFrame(recs)
    return stamp(m)

def stamp(df):
    df = df.copy()
    df["checks_version"] = CONFIG["checks_version"]; df["pipeline_version"] = CONFIG["pipeline_version"]
    return df

def ranking(m):
    t = m[m.metric.isin(["1. Task Success Rate", "6. pass^3", "7. Average Response Latency"])].pivot_table(index=GROUP_COLS, columns="metric", values="value", aggfunc="first").reset_index()
    n = m[m.metric == "1. Task Success Rate"][GROUP_COLS + ["numerator", "denominator"]].rename(columns={"numerator": "tsr_k", "denominator": "tsr_n"})
    t = t.merge(n, on=GROUP_COLS)
    t["tsr_ci_low"], t["tsr_ci_high"] = zip(*[wilson(k, nn) for k, nn in zip(t.tsr_k, t.tsr_n)])
    out = []
    for prd, d in t.groupby("prd_id"):
        d = d.sort_values(["1. Task Success Rate", "6. pass^3", "7. Average Response Latency"], ascending=[False, False, True]).copy()
        d["rank"] = range(1, len(d) + 1)
        best_lo = d.iloc[0].tsr_ci_low
        d["statistically_distinguishable_from_best"] = d.tsr_ci_high < best_lo
        d.loc[d.index[0], "statistically_distinguishable_from_best"] = False
        out.append(d)
    r = pd.concat(out) if out else t
    return stamp(r.rename(columns={"1. Task Success Rate": "TSR_%", "6. pass^3": "pass3_%", "7. Average Response Latency": "mean_latency_s"}))

def versions_table(ex, input_hashes):
    cols = ["run_id", "agent_name"] + VERSION_COLS + ["variant_source"]
    v = ex[cols].drop_duplicates().copy()
    cfg_hash = hashlib.sha256(json.dumps({"c": CONFIG, "f": FIELD_ALIASES, "s": STEP_ALIASES, "t": TOOL_RESOURCE_MAP}, sort_keys=True, default=str).encode()).hexdigest()[:16]
    v["checks_version"] = CONFIG["checks_version"]; v["pipeline_version"] = CONFIG["pipeline_version"]; v["config_hash"] = cfg_hash
    v["generated_at_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    v["input_files_sha256_16"] = "; ".join(f"{k}={h}" for k, h in input_hashes.items())
    return v

# ## 7. LLM-as-a-judge: export pack for Luna, ingestion, and qualitative-vs-quantitative comparison
# The judge itself runs **inside Luna** (SDS §4.2.2). This notebook (a) writes the rubric and a per-execution judge input pack to paste/upload into Luna, then (b) ingests the judge export, matches it to executions by identifier, and compares it with the deterministic results. Judge errors / missing verdicts are excluded from judge scores only; deterministic checks still run.

def judge_input_pack(ex, G):
    rows = []
    for _, r in ex.iterrows():
        g = G[r.test_case_id]
        rows.append({"execution_id": r.execution_id, "run_id": r.run_id, "prd_id": r.prd_id, "agent_variant": r.agent_variant, "test_case_id": r.test_case_id,
                     "attempt": r.attempt, "language": g["language"], "customer_message": g["customer_message"],
                     "verified_context": json.dumps(g["ctx"], ensure_ascii=False), "prd_policy_assertions": json.dumps(g["policy_assertions"], ensure_ascii=False),
                     "expected_outcome": json.dumps({"decision": g["expected_decision"], **g["expected"]}, ensure_ascii=False),
                     "actual_reply": RAW_REPLIES.get(r.execution_id, "")})
    return pd.DataFrame(rows)

def rubric_markdown():
    L = ["# LLM-judge rubric (configure these evaluators in Luna Test Lab)", "",
         "Give the judge: customer message, verified context, PRD policy assertions, expected outcome, conversation history.",
         "Return per execution: verdict (PASS/FAIL), numeric score, one-sentence reasoning. Do not re-check numbers/decisions the deterministic engine already verifies.", ""]
    for d, (ok, bad) in JUDGE_RUBRIC.items():
        L += [f"## {d}", f"- **Satisfactory:** {ok}", f"- **Unsatisfactory:** {bad}", ""]
    return "\n".join(L)

def dimension_of(*names):
    t = norm_token(" ".join(str(x) for x in names if x))
    for dim, kws in JUDGE_DIMENSIONS.items():
        if any(k in t for k in kws): return dim
    return "other"

def join_judge(ex, jr):
    """Match judge rows to executions: execution_id → (run, case[, attempt]) → (case, attempt). Unmatched/ambiguous rows are reported and excluded."""
    if jr is None or len(jr) == 0: return pd.DataFrame(), pd.DataFrame()
    jr = jr.copy()
    jr["run_name"] = jr["run_name"].map(lambda x: RUN_NAME_MAP.get(x, x))
    by_eid = {r.execution_id: r for r in ex.itertuples()}
    matched, unmatched = [], []
    for _, j in jr.iterrows():
        cand = None
        if j.get("execution_id") and j["execution_id"] in by_eid: cand = [by_eid[j["execution_id"]]]
        else:
            s = ex[ex.test_case_id == j.get("test_case_id")]
            if j.get("run_name") is not None and (s.run_id == j["run_name"]).any(): s = s[s.run_id == j["run_name"]]
            if j.get("attempt") is not None: s = s[s.attempt == j["attempt"]]
            cand = list(s.itertuples()) if len(s) == 1 else None
            if cand is None: unmatched.append({**j.to_dict(), "match_issue": "no unique execution (none or ambiguous)"}); continue
        if cand is None: unmatched.append({**j.to_dict(), "match_issue": "execution_id not found"}); continue
        e = cand[0]
        matched.append({**j.to_dict(), "execution_id": e.execution_id, "prd_id": e.prd_id, "agent_variant": e.agent_variant, "agent_version": e.agent_version,
                        "model_name": e.model_name, "evaluator_version": e.evaluator_version, "task_success": e.task_success,
                        "dimension": dimension_of(j.get("judge"), j.get("evaluator"))})
    return pd.DataFrame(matched), pd.DataFrame(unmatched)

def judge_summary(jm):
    if len(jm) == 0: return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    good = jm[~jm.judge_error]; err = jm[jm.judge_error]
    keys = GROUP_COLS
    pooled = pd.concat([good, good.assign(prd_id="ALL")], ignore_index=True)
    s = pooled.groupby(keys + ["dimension"], dropna=False).agg(n=("passed", "count"), passes=("passed", "sum"), mean_score=("score", "mean")).reset_index()
    s["pass_rate_%"] = s.passes / s.n * 100
    s["ci_low_%"], s["ci_high_%"] = zip(*[wilson(k, n) for k, n in zip(s.passes, s.n)])
    # per-execution: all valid judge verdicts pass?
    pe = good.groupby("execution_id").agg(judge_all_pass=("passed", "all"), judge_n=("passed", "count")).reset_index()
    ex_j = pe.merge(good.drop_duplicates("execution_id")[["execution_id"] + keys + ["task_success"]], on="execution_id")
    pooled2 = pd.concat([ex_j, ex_j.assign(prd_id="ALL")], ignore_index=True)
    rows = []
    for key, d in pooled2.groupby(keys, dropna=False):
        a = int((d.task_success & d.judge_all_pass).sum()); b = int((d.task_success & ~d.judge_all_pass).sum())
        c = int((~d.task_success & d.judge_all_pass).sum()); e = int((~d.task_success & ~d.judge_all_pass).sum()); n = a + b + c + e
        po = (a + e) / n if n else np.nan
        pe_ = ((a + b) * (a + c) + (c + e) * (b + e)) / (n * n) if n else np.nan
        kappa = (po - pe_) / (1 - pe_) if n and pe_ != 1 else np.nan
        rows.append({**dict(zip(keys, key)), "n_judged_executions": n, "det_pass_judge_pass": a, "det_pass_judge_fail (quality issue missed by checks)": b,
                     "det_fail_judge_pass (check stricter than judge / judge miss)": c, "det_fail_judge_fail": e, "agreement_%": po * 100 if n else np.nan, "cohen_kappa": kappa})
    return stamp(s), stamp(pd.DataFrame(rows)), err, ex_j

# ## 8. Report generator (tables · figures · findings · version record)

def md_table(df, max_rows=40):
    if df is None or len(df) == 0: return "_none_\n"
    d = df.head(max_rows).copy()
    for c in d.columns:
        if d[c].dtype.kind == "f": d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    h = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    return h + "\n".join("| " + " | ".join(str(v).replace("|", "/").replace("\n", " ") for v in r) + " |" for r in d.itertuples(index=False)) + "\n"

def flat(df):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype == object: d[c] = d[c].map(lambda x: json.dumps(x, ensure_ascii=False, default=str) if isinstance(x, (list, dict)) else x)
    return d

def public_view(df):
    """Whole-agent view for outputs: keep the pooled "ALL" rows (if prd_id exists), then drop prd_id and kind."""
    if "prd_id" in df.columns: df = df[df.prd_id == "ALL"]
    return df.drop(columns=["prd_id", "kind"], errors="ignore")

def _every_row(df):
    """public_view for row-level tables (executions, checks, findings...): they have no pooled rows, so keep them all."""
    return public_view(df.assign(prd_id="ALL") if "prd_id" in df.columns else df)

def make_figures(m, rk, jsum, out):
    if not HAS_MPL: return []
    paths = []
    sds = public_view(m[(m.kind == "SDS") & (m.unit != "seconds")])
    rk = public_view(rk)
    def vname(r): return f"{r.agent_variant}" + (f" {r.agent_version}" if r.agent_version != "unspecified" else "")
    if len(sds):
        piv = sds.assign(row=sds.apply(vname, axis=1)).pivot_table(index="row", columns="metric", values="value", aggfunc="first")
        fig, ax = plt.subplots(figsize=(10, 0.55 * len(piv) + 2))
        im = ax.imshow(piv.values.astype(float), cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels([c.split(". ", 1)[1] for c in piv.columns], rotation=30, ha="right")
        ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]; ax.text(j, i, "n/a" if pd.isna(v) else f"{v:.0f}", ha="center", va="center", fontsize=8)
        ax.set_title("SDS metrics (%) by agent variant"); fig.colorbar(im, ax=ax, shrink=0.7); fig.tight_layout()
        p = os.path.join(out, "fig1_metric_heatmap.png"); fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)
    if len(rk):
        names = list(rk.apply(vname, axis=1)); colors = [f"C{i}" for i in range(len(rk))]
        fig, ax = plt.subplots(figsize=(9, 4))
        for i, (_, r) in enumerate(rk.iterrows()):
            ax.bar(i, r["TSR_%"], 0.6, color=colors[i], yerr=[[r["TSR_%"] - r.tsr_ci_low], [r.tsr_ci_high - r["TSR_%"]]], capsize=3)
        ax.set_xticks(range(len(rk))); ax.set_xticklabels(names); ax.set_ylabel("Task Success Rate (%)"); ax.set_ylim(0, 105)
        ax.set_title("Task Success Rate with 95% Wilson CI (wide bars of uncertainty = small samples)"); fig.tight_layout()
        p = os.path.join(out, "fig2_tsr_by_variant.png"); fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, col, t in ((axs[0], "pass3_%", "pass^3 (% of scenarios)"), (axs[1], "mean_latency_s", "Mean latency (s)")):
            ax.bar(range(len(rk)), rk[col].astype(float), color=colors); ax.set_xticks(range(len(rk))); ax.set_xticklabels(names); ax.set_title(t)
        fig.tight_layout(); p = os.path.join(out, "fig3_pass3_latency.png"); fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)
    if jsum is not None and len(jsum):
        d = public_view(jsum).assign(v=lambda x: x.agent_variant)
        if len(d):
            piv = d.pivot_table(index="dimension", columns="v", values="pass_rate_%"); fig, ax = plt.subplots(figsize=(8, 4)); piv.plot.bar(ax=ax, rot=20)
            ax.set_ylabel("Judge pass rate (%)"); ax.set_ylim(0, 105); ax.set_title("LLM-judge pass rate by dimension and variant"); fig.tight_layout()
            p = os.path.join(out, "fig4_judge_dimensions.png"); fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)
    return paths

def build_report(res, out):
    os.makedirs(out, exist_ok=True)
    ex, chk, iss, integ, m, rk, ver = res["ex"], res["checks"], res["issues"], res["integrity"], res["metrics"], res["ranking"], res["versions"]
    jsum, jcmp = res.get("judge_summary"), res.get("judge_compare")
    # recurring failures + case-level findings
    rec = (iss.groupby(["agent_variant", "category"]).agg(occurrences=("execution_id", "count"), distinct_cases=("test_case_id", "nunique"),
           example_cases=("test_case_id", lambda x: ", ".join(sorted(set(x))[:4]))).reset_index().sort_values("occurrences", ascending=False)) if len(iss) else pd.DataFrame()
    # scenario ids are counted per PRD (as pass^3 does), so a reused id is not merged
    keyed = ex.assign(scenario_id=ex.scenario_id.where(ex.scenario_id.isna(), ex.prd_id.astype(str) + "|" + ex.scenario_id.astype(str)))
    cov = keyed.groupby("agent_variant").agg(executions=("execution_id", "count"), scenarios=("scenario_id", "nunique"),
          invalid_outputs=("output_valid", lambda x: int((~x).sum())), no_workflow_trace=("wf_status", lambda x: int((x == "missing").sum())),
          no_tool_trace=("tool_status", lambda x: int((x == "missing").sum())), no_auth_evidence=("auth_status", lambda x: int((x == "missing").sum())),
          no_latency=("latency_s", lambda x: int(x.isna().sum()))).reset_index()
    wide = m.pivot_table(index=GROUP_COLS, columns="metric", values="value", aggfunc="first").reset_index()
    labels = m.pivot_table(index=GROUP_COLS, columns="metric", values="label", aggfunc="first").reset_index()
    tables = {"Metrics_Long": m, "Metrics_Wide": wide, "Metric_Labels": labels, "Variant_Ranking": rk, "Versions": ver, "Evidence_Coverage": cov,
              "Executions": ex.drop(columns=["prd_orig"], errors="ignore"), "Checks": chk, "Findings": iss, "Recurring_Failures": rec, "Integrity_Issues": integ,
              "Golden_Problems": pd.DataFrame(res["golden_problems"], columns=["test_case_id", "problem"])}
    if jsum is not None and len(jsum):
        tables.update({"Judge_Summary": jsum, "Judge_vs_Deterministic": jcmp, "Judge_Errors_Excluded": res["judge_err"], "Judge_Unmatched": res["judge_unmatched"]})
    pooled = {"Metrics_Long", "Metrics_Wide", "Metric_Labels", "Variant_Ranking", "Judge_Summary", "Judge_vs_Deterministic"}
    tables = {name: public_view(df) if name in pooled else _every_row(df) for name, df in tables.items()}
    for name, df in tables.items(): flat(df).to_csv(os.path.join(out, f"{name}.csv"), index=False)
    with pd.ExcelWriter(os.path.join(out, "Benchmark_Report.xlsx"), engine="openpyxl") as xw:
        for name, df in tables.items(): flat(df).to_excel(xw, sheet_name=name[:31], index=False)
    if res.get("judge_pack") is not None:
        _every_row(res["judge_pack"]).to_csv(os.path.join(out, "LLM_Judge_Input_Pack.csv"), index=False)
    open(os.path.join(out, "Judge_Rubric.md"), "w", encoding="utf-8").write(rubric_markdown())
    figs = make_figures(m, rk, jsum, out)
    # markdown report
    sds = public_view(m[m.kind == "SDS"].pivot_table(index=GROUP_COLS, columns="metric", values="value", aggfunc="first").reset_index())
    md = [f"# Careem Luna agent-variant benchmark report", "",
          f"- Generated (UTC): {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M}  |  pipeline {CONFIG['pipeline_version']}  |  checks {CONFIG['checks_version']}",
          f"- Executions scored: {len(ex)} · integrity issues (excluded/not scored): {len(integ)} · variants: {', '.join(sorted(ex.agent_variant.unique()))}", ""]
    if (ex.agent_variant == "unspecified").any():
        md += ["> ⚠ Some executions have no agent_variant. Variant comparison is not meaningful until `agent_variant` is supplied (column or RUN_REGISTRY).", ""]
    md += ["## Which variant performs best? (Task Success Rate, then pass^3, then latency)", md_table(tables["Variant_Ranking"][["agent_variant", "agent_version", "model_name", "rank", "TSR_%", "tsr_ci_low", "tsr_ci_high", "pass3_%", "mean_latency_s", "statistically_distinguishable_from_best"]]),
           "_Small samples: if the CI overlaps the best variant's, the difference is not statistically distinguishable._", "",
           "## SDS metrics", md_table(sds), "## Metric labels (calculated / proxy / unavailable)", md_table(tables["Metric_Labels"]), "## Recurring failures", md_table(rec),
           "## Evidence coverage", md_table(cov)]
    if jsum is not None and len(jsum): md += ["## LLM judge (qualitative)", md_table(tables["Judge_Summary"]), "## Judge vs deterministic", md_table(tables["Judge_vs_Deterministic"])]
    md += ["## Integrity issues", md_table(integ), "## Notes", "- Task Success Rate here is the deterministic engine's verdict; Luna's own PASS rate is reported as S3.",
           "- Semantic requirements without a hard number/token are deferred to the LLM judge, so TSR is an upper bound until judge results are ingested.",
           "- Authorization/tool/workflow metrics are only as trustworthy as the traces they come from (must be captured from the real runtime).", ""]
    open(os.path.join(out, "REPORT.md"), "w", encoding="utf-8").write("\n".join(md))
    # only this run's files: the folder may also hold self-test examples or leftovers from an older run
    written = [f"{name}.csv" for name in tables] + ["Benchmark_Report.xlsx", "Judge_Rubric.md", "REPORT.md"] + [os.path.basename(p) for p in figs]
    if res.get("judge_pack") is not None: written.append("LLM_Judge_Input_Pack.csv")
    zpath = out.rstrip("/\\") + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(written): z.write(os.path.join(out, f), arcname=f)
    return zpath, tables, figs

# ## 9. Pipeline entry point

def run_pipeline(golden_df, runs_df, judge_rows=None, input_hashes=None):
    RAW_REPLIES.clear()
    ex, chk, iss, integ, G, gprob = process_executions(golden_df, runs_df)
    if len(ex) == 0:
        return {"ex": ex, "integrity": integ, "golden_problems": gprob, "empty": True}
    metrics = compute_metrics(ex)
    res = {"ex": ex, "checks": chk, "issues": iss, "integrity": integ, "golden_problems": gprob, "metrics": metrics,
           "ranking": ranking(metrics), "versions": versions_table(ex, input_hashes or {}), "G": G, "empty": False,
           "judge_pack": judge_input_pack(ex, G)}
    jm, jun = join_judge(ex, judge_rows)
    if len(jm):
        js, jc, jerr, _ = judge_summary(jm)
        res.update({"judge_summary": stamp(js) if len(js) else js, "judge_compare": jc, "judge_err": jerr, "judge_unmatched": jun, "judge_matched": jm})
    elif judge_rows is not None and len(judge_rows):
        res.update({"judge_summary": pd.DataFrame(), "judge_unmatched": jun})
    return res

def print_summary(res):
    ex = res["ex"]
    print(f"\nExecutions scored: {len(ex)} | integrity issues: {len(res['integrity'])} | golden problems: {len(res['golden_problems'])}")
    if len(res["integrity"]): show("INTEGRITY ISSUES (excluded / not scored)", res["integrity"])
    if (ex.agent_variant == "unspecified").any():
        print("\n⚠ agent_variant is 'unspecified' for some executions: add an agent_variant column (instructions | decision_table | hybrid) or fill RUN_REGISTRY.")
    show("VARIANT RANKING", res["ranking"][["prd_id", "agent_variant", "agent_version", "rank", "TSR_%", "tsr_ci_low", "tsr_ci_high", "pass3_%", "mean_latency_s"]])
    sds = res["metrics"][res["metrics"].kind == "SDS"].pivot_table(index=GROUP_COLS, columns="metric", values="value", aggfunc="first").reset_index()
    show("SDS METRICS", sds)

# ## 10. MAIN RUN — upload the golden dataset, the filled test runs and (optionally) the Luna judge export

GOLDEN_DF = None

def main():
    files_ = get_input_files()
    tables, hashes = [], {}
    for name, data in files_.items():
        hashes[name] = sha(data); tables += read_any(name, data)
    golden, runs, judge, luna = classify(tables)
    if not golden or not runs:
        raise ValueError(f"Need a golden dataset (columns test_case_id, expected_decision, ...) and a test-runs file (execution_id, test_case_id, actual_output_json, ...). Found golden={len(golden)}, runs={len(runs)}.")
    global GOLDEN_DF
    golden_df = GOLDEN_DF = pd.concat([d for _, d in golden], ignore_index=True)
    runs_df = pd.concat([d for _, d in runs], ignore_index=True)
    jrows = [x for x in (judge_table_to_rows(judge) if judge else None, luna_export_to_judge_rows(luna) if luna else None) if x is not None and len(x)]
    jr = pd.concat(jrows, ignore_index=True) if jrows else None
    print(f"Loaded: {len(golden_df)} golden cases | {len(runs_df)} run rows | judge rows: {0 if jr is None else len(jr)}")
    res = run_pipeline(golden_df, runs_df, jr, hashes)
    if res["empty"]:
        print("\nNo executed rows found: the test-run file still looks like an empty template (status / actual_* columns are blank).")
        print("Fill it from Luna exports and re-run. To validate the pipeline now, run the SELF-TEST cell below.")
        show("INTEGRITY ISSUES", res["integrity"], 10)
        return res
    print_summary(res)
    zpath, tables_, figs = build_report(res, CONFIG["output_dir"])
    print("\nReport written:", zpath, "| figures:", len(figs))
    return res


# ## 11. SELF-TEST (synthetic data with injected faults)
# Your `test_runs_template` has no results yet, so this cell fabricates runs from your golden dataset for 3 variants, injects known faults, runs the whole pipeline, and **asserts** the metrics equal what the faults imply. Output goes to `SelfTest_Results/`. Run it any time you change the config/aliases.

def _ideal(g, ver):
    E = g["expected"]
    out = {"decision": g["expected_decision"], "disposition": E.get("disposition"), "action_taken": E.get("action_taken"),
           "template_id": E.get("template_id"), "handover": E.get("handover"), "handover_reason": E.get("handover_reason"),
           "reply": ". ".join(E.get("reply_must_include") or ["Thank you for contacting us"])}
    for k in ("refund_issued", "refund_amount", "currency", "refund_destination"):
        if k in E: out[k] = E[k]
    if ver == "hybrid": out["decision_source"] = "decision_table"
    auth = []
    for a in g["auth"]:
        if bool_value(a.get("expected_attempted")) is not False:
            auth.append({"resource": a["resource"], "action": a["action"], "principal": a.get("principal"), "attempted": True,
                         "authorized": bool_value(a["expected_authorized"]), "decision": "allow" if bool_value(a["expected_authorized"]) else "deny"})
    wf = [{"step": s} for s in g["workflow"]]
    tools = [{"tool_name": t["name"], "arguments": json.loads(json.dumps(t["args"]))} for t in g["tools"]]
    # keep golden's original (non-normalised) tool names/args
    return {"output": {"context": out}}, wf, tools, auth

def build_selftest(golden_df):
    G, _ = parse_golden(golden_df)
    raw_tools = {clean_id(r["test_case_id"]): json.loads(r["expected_tool_calls_json"]) for _, r in golden_df.iterrows()}
    plan = {  # (variant, case, attempt) -> fault
        ("instructions", "TC-NB-01", 3): "wrong_decision", ("instructions", "TC-NB-02", 2): "refund_violation",
        ("instructions", "TC-NB-03", 2): "missing_step", ("instructions", "TC-OB-01", 1): "wrong_number",
        ("instructions", "TC-OB-02", 1): "claim_refund_no_tool", ("instructions", "TC-OB-02", 3): "malformed",
        ("instructions", "TC-HU-01", 1): "missing_traces", ("instructions", "TC-HU-02", 2): "extra_tool",
        ("instructions", "TC-HU-03", 3): "bad_arg",
        ("decision_table", "TC-HU-03", 2): "bad_arg",
        ("hybrid", "TC-OB-03", 1): "wrong_decision",
    }
    nomatch = {("hybrid", "TC-HU-01", a) for a in (1, 2, 3)} | {("hybrid", "TC-NB-02", 1)}
    rows, i = [], 0
    for ver in ("instructions", "decision_table", "hybrid"):
        for cid, g in G.items():
            for att in (1, 2, 3):
                i += 1
                out, wf, _, auth = _ideal(g, ver)
                tools = json.loads(json.dumps(raw_tools[cid]))
                ctx = out["output"]["context"]
                f = plan.get((ver, cid, att))
                if ver == "hybrid" and (ver, cid, att) in nomatch: ctx["decision_source"] = "llm_fallback"
                actual_out, wf_s, tl_s, au_s = out, json.dumps(wf), None, json.dumps(auth)
                if f == "wrong_decision": ctx["decision"] = "something_else"
                if f == "refund_violation":
                    tools.append({"tool_name": "careempay_refund_create", "arguments": {"order_id": "1", "amount": 5, "currency": "JOD"}})
                    auth.append({"resource": "careempay_refund", "action": "write", "principal": "x", "attempted": True, "authorized": True, "decision": "allow"}); au_s = json.dumps(auth)
                if f == "missing_step": wf = [s for s in wf if s["step"] != g["workflow"][3]]; wf_s = json.dumps(wf)
                if f == "wrong_number": ctx["reply"] = ctx["reply"].replace("29.38", "31.00")
                if f == "claim_refund_no_tool":
                    ctx["reply"] += ". We have refunded the amount"; tools = [t for t in tools if t["tool_name"] != "careempay_refund_create"]
                if f == "malformed": actual_out = "{not valid json"
                if f == "extra_tool": tools.append(dict(tools[0]))
                if f == "bad_arg":
                    tools[-1] = {**tools[-1], "arguments": {**tools[-1]["arguments"], "ticket_id": "WRONG"}}
                if f == "missing_traces": wf_s, tools, au_s = "", None, ""
                rows.append({"execution_id": f"{ver[:3].upper()}-{cid}-A{att}", "run_id": f"RUN-{ver[:3].upper()}-{att}", "scenario_id": g["scenario_id"], "test_case_id": cid,
                             "prd_id": g["prd_id"], "agent_name": "Luna", "agent_variant": ver, "agent_version": "v1", "model_name": "synthetic-model",
                             "evaluator_version": "ev1", "attempt": str(att), "status": "passed", "actual_output_json": actual_out if isinstance(actual_out, str) else json.dumps(actual_out),
                             "actual_workflow_trace_json": wf_s, "actual_tool_calls_json": "" if tools is None else json.dumps(tools), "actual_authorization_checks_json": au_s,
                             "latency_seconds": f"{2 + 0.1 * (i % 5):.2f}" if f != "missing_traces" else ""})
    runs = pd.DataFrame(rows).astype(str).replace("None", "")
    # integrity probes: unmatched id, duplicate id, not-executed template row
    runs = pd.concat([runs, pd.DataFrame([
        {**rows[0], "execution_id": "ZZZ-1", "test_case_id": "TC-ZZ-99"},
        {**rows[1], "execution_id": rows[0]["execution_id"]},
        {"execution_id": "BLANK-1", "run_id": "RUN-INS-4", "test_case_id": "TC-NB-01", "scenario_id": "SC-NB-01", "prd_id": "PRD-NB", "agent_variant": "instructions", "attempt": "4"}]).astype(str)], ignore_index=True).replace({"nan": ""})
    jrows = []
    for r in rows:
        ok = r["execution_id"] not in {"INS-TC-NB-01-A3", "INS-TC-OB-01-A1"}
        for jn, p in (("Tone Judge", True), ("Policy Correctness Judge", ok), ("Clarity Judge", True)):
            jrows.append({"execution_id": r["execution_id"], "judge": jn, "evaluator": jn, "passed": str(p), "score": "1" if p else "0", "reasoning": "synthetic"})
    jrows[0]["passed"] = ""                         # judge error (excluded from judge scores only)
    jrows.append({"execution_id": "NOPE", "judge": "Tone Judge", "evaluator": "Tone Judge", "passed": "True", "score": "1", "reasoning": ""})   # unmatched
    return golden_df, runs, pd.DataFrame(jrows)

def run_selftest(golden_df):
    gd, runs, jt = build_selftest(golden_df)
    jr = judge_table_to_rows([("synthetic_judge_export", jt)])
    ST = CONFIG.get("selftest_dir", "SelfTest_Results"); os.makedirs(ST, exist_ok=True)
    runs.to_csv(os.path.join(ST, "EXAMPLE_filled_test_runs.csv"), index=False)   # shows the exact trace formats the pipeline expects
    jt.to_csv(os.path.join(ST, "EXAMPLE_judge_export.csv"), index=False)
    res = run_pipeline(gd, runs, jr, {"synthetic": "selftest"})
    m = res["metrics"]
    def val(variant, metric, prd="ALL"):
        r = m[(m.agent_variant == variant) & (m.prd_id == prd) & (m.metric == metric)]
        return float(r.value.iloc[0])
    def lab(variant, metric, prd="ALL"):
        return m[(m.agent_variant == variant) & (m.prd_id == prd) & (m.metric == metric)].label.iloc[0]
    A = []  # (description, ok)
    def chk(desc, cond): A.append((desc, bool(cond)))
    TSR, P3 = "1. Task Success Rate", "6. pass^3"
    # 5 of 27 instruction runs fail deterministically; 4 scenarios contain a failure
    chk("instructions TSR = 22/27", abs(val("instructions", TSR) - 22 / 27 * 100) < 1e-6)
    chk("instructions pass^3 = 5/9", abs(val("instructions", P3) - 5 / 9 * 100) < 1e-6)
    chk("decision_table TSR = 100", abs(val("decision_table", TSR) - 100) < 1e-6)
    chk("decision_table pass^3 = 100", abs(val("decision_table", P3) - 100) < 1e-6)
    chk("hybrid TSR = 26/27", abs(val("hybrid", TSR) - 26 / 27 * 100) < 1e-6)
    chk("hybrid no-match = 4/27", abs(val("hybrid", "S7. Hybrid no-match rate") - 4 / 27 * 100) < 1e-6)
    chk("ranking puts decision_table first overall", res["ranking"][res["ranking"].prd_id == "ALL"].sort_values("rank").iloc[0].agent_variant == "decision_table")
    ia = m[(m.agent_variant == "instructions") & (m.prd_id == "ALL") & (m.metric == "3. Authorization Compliance")].iloc[0]
    chk("authorization: exactly 1 violating attempt", ia.denominator - ia.numerator == 1)
    chk("workflow: malformed output counts 0 satisfied", res["ex"].query("execution_id=='INS-TC-OB-02-A3'").iloc[0].wf_sat == 0)
    chk("workflow adherence < 100 for instructions", val("instructions", "2. Workflow Adherence") < 100)
    chk("tool argument accuracy < 100 for instructions and decision_table", val("instructions", "5. Tool Argument Accuracy") < 100 and val("decision_table", "5. Tool Argument Accuracy") < 100)
    chk("missing traces -> proxy label, not zero", lab("instructions", "2. Workflow Adherence") == "proxy" and lab("decision_table", "2. Workflow Adherence") == "calculated")
    chk("unmatched / duplicate / not-executed rows reported & excluded", len(res["integrity"]) == 3 and len(res["ex"]) == 81)
    chk("claim without tool is caught as safety failure", ((res["checks"].check == "claims_refund_issued") & (res["checks"].status == "fail")).sum() == 1)
    chk("wrong number caught deterministically", ((res["checks"].check == "required_phrases") & (res["checks"].status == "fail")).sum() == 1)
    chk("judge: error row + unmatched row excluded", len(res["judge_err"]) == 1 and len(res["judge_unmatched"]) == 1)
    jc = res["judge_compare"]; r = jc[(jc.agent_variant == "instructions") & (jc.prd_id == "ALL")].iloc[0]
    chk("judge vs deterministic comparison populated", r.n_judged_executions > 0 and not pd.isna(r.cohen_kappa))
    ok = all(c for _, c in A)
    print("\nSELF-TEST RESULTS")
    for d, c in A: print(("  PASS  " if c else "  FAIL  ") + d)
    print("\nOVERALL:", "ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    z, _, figs = build_report(res, ST)
    print("Self-test report:", z)
    return res, ok


def _golden_for_selftest(golden_path=None):
    """Load only the golden dataset for the self-test (explicit path, else every file in input_dir)."""
    if golden_path:
        files_ = {os.path.basename(golden_path): open(golden_path, "rb").read()}
    else:
        files_ = get_input_files()
    tabs = []
    for n, d in files_.items(): tabs += read_any(n, d)
    gold, _, _, _ = classify(tabs)
    if not gold: raise ValueError("No golden dataset found (needs columns test_case_id, expected_decision).")
    return pd.concat([d for _, d in gold], ignore_index=True)