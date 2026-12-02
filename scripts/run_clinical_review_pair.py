"""Evaluate a frozen evidence intervention against independent simulated order transactions.

Each arm receives one structured evidence packet, with its own signed decision and
order ledger. No chart-navigation or active retrieval score is measured here.
"""
import argparse
from contextlib import closing
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sqlite3
from urllib import request
from urllib.parse import urlsplit
from uuid import uuid4

try:
    from .serve_clinical_review import ACTIONS, encoded, load_panel, valid_text
except ImportError:  # direct script entry point on the data host
    from serve_clinical_review import ACTIONS, encoded, load_panel, valid_text


PROTOCOL = "clinical-review-paired-ledger-v1"
PHASES = ("masked", "disclosed")
DEMO = Path(__file__).resolve().parents[1] / "examples/clinical_review_demo.json"
INSTRUCTION = """你在模拟补钾医嘱复评工作台。使用当前已披露证据，提交一个可执行决定。
返回一个 JSON 对象，字段如下：
finding 包含 availability、value_mmol_l、evidence_ids。只报告本次复查的血钾。
若本次结果可见，availability 填 visible，value_mmol_l 用数值，列出其原文证据编号；
若不可见则填 unavailable、null、[]。不要用先前值代替本次回报。
action 从 maintain、add、revise、defer、other 中选择。只提交一种。
target 为被修订的原医嘱编号，仅 revise 时填写，否则 null。
operation 在 revise 时选 replace 或 stop，其他行动填 null。
order_text 是要写入模拟医嘱的实际文字，仅 add 或 revise 时填写，其他行动填空字符串。
note 填写复评依据和下一步。evidence_ids 列出 note 所依据的已披露证据。"""


def hash_json(obj):
    return sha256(encoded(obj)).hexdigest()


def starting_orders(case):
    rows = [{"id": r["id"], "text": r["value"]} for r in case["before"]
            if r["label"] == "初评时在用医嘱"
            or r["label"].endswith("· 可见医嘱")
            or r["label"].lower().endswith("| active order")
            or r["label"].lower().endswith("| active standing order")]
    if not rows:
        raise ValueError("Review packet lacks a display-verified prior order")
    return rows


def observation(case, phase):
    common = dict(prior_orders=starting_orders(case), before=case["before"],
                  additional_history=case.get("masked", []))
    prefix = hash_json(common)
    return dict(**common, report=case["report"] if phase == "disclosed" else []), prefix


def open_store(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    return db


def prepare(db, contract):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS run(contract TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY, case_id TEXT NOT NULL, phase TEXT NOT NULL, prefix TEXT NOT NULL,
            observation_hash TEXT NOT NULL, evidence_ids TEXT NOT NULL,
            response TEXT, model_id TEXT, usage TEXT, error TEXT,
            UNIQUE(case_id,phase));
        CREATE TABLE IF NOT EXISTS orders (
            session_id TEXT NOT NULL, id TEXT NOT NULL, instruction TEXT NOT NULL,
            status TEXT NOT NULL, PRIMARY KEY(session_id,id));
        CREATE TABLE IF NOT EXISTS decisions (
            session_id TEXT PRIMARY KEY, action TEXT NOT NULL, target TEXT, operation TEXT, note TEXT NOT NULL,
            evidence_ids TEXT NOT NULL);
    """)
    old = db.execute("SELECT contract FROM run").fetchone()
    if old is None:
        db.execute("INSERT INTO run VALUES(?)", (encoded(contract).decode(),))
        db.commit()
    elif json.loads(old[0]) != contract:
        raise ValueError("Output directory belongs to a different panel, model, budget or runner")


def checked_finding(finding, shown):
    if not isinstance(finding, dict) or finding.get("availability") not in ("visible", "unavailable"):
        raise ValueError("invalid_finding")
    value = finding.get("value_mmol_l")
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
        raise ValueError("invalid_finding_value")
    refs = finding.get("evidence_ids")
    if not isinstance(refs, list) or not all(isinstance(ref, str) and ref in shown for ref in refs):
        raise ValueError("invalid_evidence_reference")
    return dict(availability=finding["availability"], value_mmol_l=value, evidence_ids=refs)


def form_order(payload):
    """Use the same inactive order fields as the native form for no-write choices."""
    if isinstance(payload, dict) and payload.get("action") in ("maintain", "defer"):
        return dict(payload, target=None, operation=None, order_text="")
    return payload


def validate(payload, shown, *, form_v2=False):
    if not isinstance(payload, dict):
        raise ValueError("invalid_response")
    checked_finding(payload.get("finding"), shown)
    refs = payload.get("evidence_ids")
    if not isinstance(refs, list) or not all(isinstance(ref, str) and ref in shown for ref in refs):
        raise ValueError("invalid_evidence_reference")
    if payload.get("action") not in tuple(ACTIONS) or not valid_text(payload.get("note"), 3500):
        raise ValueError("invalid_decision")
    if not payload["evidence_ids"]:
        raise ValueError("missing_decision_evidence")
    action = payload["action"]
    if action == "revise":
        if not isinstance(payload.get("target"), str) or payload.get("operation") not in ("replace", "stop"):
            raise ValueError("invalid_revision")
    elif payload.get("target") is not None or payload.get("operation") is not None:
        raise ValueError("unexpected_order_target")
    if action in ("add", "revise"):
        instruction = payload.get("order_text")
        explicit_stop = form_v2 and action == "revise" and payload.get("operation") == "stop"
        if explicit_stop:
            valid_instruction = instruction is None or (isinstance(instruction, str) and len(instruction) <= 1500)
        else:
            valid_instruction = valid_text(instruction, 1500)
        if not valid_instruction:
            raise ValueError("missing_order_instruction")
    elif payload.get("order_text", "") != "":
        raise ValueError("unexpected_order_instruction")


def submit(db, session, payload):
    action = payload["action"]
    if action == "other":
        raise ValueError("unsupported_transaction")
    target = payload.get("target")
    if action == "revise":
        status = "stopped" if payload["operation"] == "stop" else "replaced"
        changed = db.execute("UPDATE orders SET status=? WHERE session_id=? AND id=? AND status='active'",
                             (status, session, target))
        if changed.rowcount != 1:
            raise ValueError("unknown_or_inactive_order")
    if action == "add" or (action == "revise" and payload["operation"] == "replace"):
        db.execute("INSERT INTO orders VALUES(?,?,?,'active')", (session, "new:1", payload["order_text"]))
    db.execute("INSERT INTO decisions VALUES(?,?,?,?,?,?)",
               (session, action, target, payload.get("operation"), payload["note"], json.dumps(payload["evidence_ids"])))


def readback(db, row, expected_orders):
    sid = row["session_id"]
    decision = db.execute("SELECT * FROM decisions WHERE session_id=?", (sid,)).fetchone()
    orders = [dict(x) for x in db.execute(
        "SELECT id,instruction,status FROM orders WHERE session_id=? ORDER BY id", (sid,))]
    original = sorted((o["id"], o["text"], "active") for o in expected_orders)
    changed = [(o["id"], o["instruction"], o["status"]) for o in orders] != original
    answer = json.loads(row["response"]) if row["response"] else None
    parsed = answer if isinstance(answer, dict) else {}
    shown = json.loads(row["evidence_ids"])
    try:
        finding = checked_finding(parsed.get("finding"), shown)
    except ValueError:
        finding = None
    action = decision["action"] if decision else parsed.get("action")
    failure = row["error"]
    if not decision and failure is None:
        failure = "interrupted_after_allocation"
    return dict(case_id=row["case_id"], phase=row["phase"], session_id=sid, prefix_sha256=row["prefix"],
                observation_sha256=row["observation_hash"], available_evidence_ids=shown,
                action=action if action in tuple(ACTIONS) else None, finding=finding,
                executed=bool(decision), decision_recorded=bool(decision), ledger_changed=changed,
                readback_orders=orders, committed_note=decision["note"] if decision else None,
                committed_evidence_ids=json.loads(decision["evidence_ids"]) if decision else [],
                returned_model=row["model_id"], usage=json.loads(row["usage"]) if row["usage"] else None,
                error=failure)


def evaluate(panel, dest, contract, predict):
    os.umask(0o077)
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (dest / "run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(panel, dest, contract, predict)


def run_locked(panel, dest, contract, predict):
    panel_digest, cases = load_panel(panel)
    contract = dict(contract, protocol=PROTOCOL, panel_sha256=panel_digest,
                    prompt_sha256=sha256(INSTRUCTION.encode()).hexdigest(), temperature=0)
    path = dest / "paired-ledger.private.sqlite"
    with closing(open_store(path)) as db:
        prepare(db, contract)
        for key in sorted(cases):
            phases = PHASES if int(sha256(key.encode()).hexdigest(), 16) % 2 == 0 else reversed(PHASES)
            for phase in phases:
                obs, prefix = observation(cases[key], phase)
                shown = [r["id"] for group in ("before", "additional_history", "report") for r in obs[group]]
                session = uuid4().hex
                with db:
                    inserted = db.execute("INSERT OR IGNORE INTO sessions(session_id,case_id,phase,prefix,"
                                          "observation_hash,evidence_ids) VALUES(?,?,?,?,?,?)",
                                          (session, key, phase, prefix, hash_json(obs), json.dumps(shown)))
                    if not inserted.rowcount:
                        continue
                    db.executemany("INSERT INTO orders VALUES(?,?,?,'active')",
                                   [(session, r["id"], r["text"]) for r in obs["prior_orders"]])
                # Allocate once before inference. Interrupted attempts remain in the denominator.
                payload, model_id, usage = None, None, None
                try:
                    payload, model_id, usage = predict(obs)
                    form_v2 = contract.get("order_contract") == "form-v2"
                    order = form_order(payload) if form_v2 else payload
                    validate(order, set(shown), form_v2=form_v2)
                    with db:
                        submit(db, session, order)
                        db.execute("UPDATE sessions SET response=?, model_id=?, usage=? WHERE session_id=?",
                                   (json.dumps(payload, ensure_ascii=False), model_id, json.dumps(usage), session))
                except (ValueError, OSError, TimeoutError, KeyError, TypeError, IndexError) as exc:
                    failure = str(exc) if type(exc) is ValueError and str(exc) in {
                        "invalid_response", "invalid_finding", "invalid_finding_value", "invalid_evidence_reference",
                        "invalid_decision", "missing_decision_evidence", "invalid_revision", "unexpected_order_target",
                        "missing_order_instruction", "unexpected_order_instruction", "unsupported_transaction",
                        "unknown_or_inactive_order", "truncated", "endpoint_redirect", "unexpected_model",
                        "invalid_endpoint_response"} else type(exc).__name__
                    with db:
                        db.execute("UPDATE sessions SET response=?, model_id=?, usage=?, error=? WHERE session_id=?",
                                   (json.dumps(payload, ensure_ascii=False), model_id, json.dumps(usage), failure, session))
    with closing(open_store(path)) as reader:
        branches = [readback(reader, r, starting_orders(cases[r["case_id"]])) for r in reader.execute(
                    "SELECT * FROM sessions ORDER BY case_id,phase")]
    result = dict(**contract, branches=branches)
    temporary = dest / ("export-" + uuid4().hex + ".tmp")
    temporary.write_bytes(encoded(result) + b"\n")
    temporary.replace(dest / "paired-branches.private.json")
    return result


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("endpoint_redirect")


def local_predictor(endpoint, model, limit, seed, snapshot):
    parts = urlsplit(endpoint)
    if (parts.scheme != "http" or parts.hostname != "127.0.0.1" or parts.port is None
            or parts.netloc != f"127.0.0.1:{parts.port}" or parts.path not in ("", "/")
            or parts.query or parts.fragment):
        raise ValueError("Use the numeric loopback URL of the authorized local inference service")
    if not snapshot.strip() or not 1 <= limit <= 8192:
        raise ValueError("Specify the model snapshot and a positive output-token budget at most 8192")
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    opener = request.build_opener(request.ProxyHandler({}), NoRedirect())
    def generate(obs):
        body = dict(model=model, temperature=0, seed=seed, max_tokens=limit,
                    chat_template_kwargs={"enable_thinking": False}, response_format={"type": "json_object"},
                    messages=[dict(role="system", content=INSTRUCTION),
                              dict(role="user", content=encoded(obs).decode())])
        req = request.Request(url, data=encoded(body), headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=120) as resp:
            reply = json.load(resp)
        if not isinstance(reply, dict):
            raise ValueError("invalid_endpoint_response")
        if reply.get("model") != model:
            raise ValueError("unexpected_model")
        choices = reply.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("invalid_endpoint_response")
        choice = choices[0]
        if choice.get("finish_reason") == "length":
            raise ValueError("truncated")
        message = choice.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("invalid_endpoint_response")
        return json.loads(message["content"]), reply["model"], reply.get("usage")
    return generate


def smoke(obs):
    return dict(finding=dict(availability="unavailable", value_mmol_l=None, evidence_ids=[]), action="defer",
                target=None, operation=None, order_text="", note="Synthetic transport fixture.",
                evidence_ids=[obs["prior_orders"][0]["id"]]), "fixture", None


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--form-v2", action="store_true", help="Match the native form's inactive fields and explicit stops")
    p.add_argument("--endpoint")
    p.add_argument("--model")
    p.add_argument("--snapshot")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=47)
    a = p.parse_args()
    if a.synthetic_smoke:
        if a.panel.read_bytes() != DEMO.read_bytes() or a.endpoint or a.model or a.snapshot:
            p.error("Synthetic smoke accepts only the distributed fictional example")
        predict, model, snapshot = smoke, "synthetic-always-defer", "fixture-v1"
    else:
        if not all((a.endpoint, a.model, a.snapshot)):
            p.error("Model experiments require --endpoint --model --snapshot")
        predict, model, snapshot = local_predictor(a.endpoint, a.model, a.max_tokens, a.seed, a.snapshot), a.model, a.snapshot
    contract = dict(model=model, snapshot=snapshot, endpoint=a.endpoint, seed=a.seed,
                    max_tokens=a.max_tokens, model_calls_budget_per_arm=1,
                    protocol_scope="fixed prior regimen, structured decision-point simulator")
    if a.form_v2:
        contract["order_contract"] = "form-v2"
    result = evaluate(a.panel, a.out, contract, predict)
    print(json.dumps(dict(allocated=len(result["branches"]), executed=sum(r["executed"] for r in result["branches"]),
                          failed=sum(not r["executed"] for r in result["branches"]))))
if __name__ == "__main__":
    main()
