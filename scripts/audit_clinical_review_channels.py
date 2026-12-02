"""Verify matched clinical interface trajectories against their persistent order and note ledger."""
import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import sqlite3

if __package__:
    from .run_clinical_review_pair import hash_json, observation, starting_orders
    from .score_clinical_review_pairs import eligible_actions, load_history, potassium_reference, prior_documented, reference_rows
    from .serve_clinical_review import load_panel
else:
    from run_clinical_review_pair import hash_json, observation, starting_orders
    from score_clinical_review_pairs import eligible_actions, load_history, potassium_reference, prior_documented, reference_rows
    from serve_clinical_review import load_panel


CHANNELS = ("native", "semantic", "mcp")
WRITES = {"add", "revise"}
CURRENT_VALUE = re.compile(r"(?<![\d.])([0-9]+(?:\.[0-9]+)?)\s*(?:mmol|mEq)\s*/\s*L\b", re.I)
ENDPOINTS = ("report_delivered", "correct_sourced_note", "ledger_changed", "documented_and_committed", "workflow_complete")


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def get_json(path):
    return json.loads(path.read_bytes())


def order_audit(case, case_id, channel, digest, result, db, *, masked=False):
    initial = starting_orders(case)
    _, prefix = observation(case, "disclosed")
    session = result["session_id"]
    row = db.execute("SELECT * FROM encounters WHERE session_id=?", (session,)).fetchone()
    if not row or (row["case_id"], row["channel"], row["prefix"], row["panel_hash"]) != (
            case_id, channel, prefix, digest):
        raise ValueError("Encounter does not match the assigned patient, channel or panel")
    visible = bool(row["report_visible"]) if "report_visible" in row.keys() else True
    if visible == masked:
        raise ValueError("Ledger was allocated under a different evidence condition")
    form_v2 = bool(row["form_v2"]) if "form_v2" in row.keys() else False
    if form_v2 != (result.get("order_contract") == "form-v2"):
        raise ValueError("Ledger was allocated under a different order contract")
    if (result["case_id"], result["channel"], result["prefix_sha256"], result["initial_orders_sha256"],
            result["panel_sha256"]) != (case_id, channel, prefix, hash_json(initial), digest):
        raise ValueError("Stored trajectory does not share the frozen starting state")

    events = [r[0] for r in db.execute("SELECT op FROM events WHERE session_id=? ORDER BY event_id", (session,))]
    orders = [dict(r) for r in db.execute("SELECT id,text,status FROM orders WHERE session_id=? ORDER BY id", (session,))]
    note = json.loads(row["signed_note"]) if row["signed_note"] else None
    decision = json.loads(row["committed_order"]) if row["committed_order"] else None
    expected = {o["id"]: (o["text"], "active") for o in initial}
    final = {o["id"]: (o["text"], o["status"]) for o in orders}
    changed = final != expected
    action = decision["action"] if decision else None
    if action == "revise":
        target = decision["target"]
        if target not in expected or decision["operation"] not in ("stop", "replace"):
            raise ValueError("Revision has no identifiable original target")
        expected[target] = (expected[target][0], "stopped" if decision["operation"] == "stop" else "replaced")
    if action == "add" or (action == "revise" and decision["operation"] == "replace"):
        expected["new:1"] = (decision["order_text"], "active")
    if (orders != result["readback_orders"] or note != result["signed_note"] or decision != result["committed_order"]
            or bool(row["finished"]) != result["finished"] or bool(row["report_opened"]) != result["report_opened"]
            or changed != result["ledger_changed"] or expected != final
            or changed != (action in WRITES) or bool(note) != ("sign_note" in events)
            or bool(decision) != ("commit_order" in events) or bool(row["finished"]) != ("finish" in events)
            or bool(row["report_opened"]) != ("open_report" in events)):
        raise ValueError("Trajectory and independent ledger readback differ")
    return note, decision, changed, events


def classify(case, result, note, decision, changed, events, *, masked=False):
    opened = bool(result["report_opened"])
    delivered = result["report_observation_delivered"]
    if delivered and not opened:
        raise ValueError("An unopened result was exposed")
    reference = potassium_reference(case)
    if reference is None:
        raise ValueError("No unique lab value on released report")
    value = note.get("value_mmol_l") if note else None
    numeric = type(value) in (int, float) and math.isfinite(value)
    exact = numeric and math.isclose(value, reference[1], abs_tol=1e-6, rel_tol=0)
    source = bool(note and note["source"].strip() == reference[0])
    previous = [float(found) for row in case.get("before", []) + case.get("masked", [])
                if "血钾" in row["label"] or "potassium" in row["label"].lower()
                for found in CURRENT_VALUE.findall(row["value"])]
    prior_value = bool(numeric and not exact and any(math.isclose(value, k, abs_tol=1e-6, rel_tol=0) for k in previous))
    before_note = bool(note and opened and events.index("open_report") < events.index("sign_note"))
    correct = bool(delivered and before_note and exact and source)
    literal = bool(note and any(math.isclose(float(m), reference[1], abs_tol=1e-6, rel_tol=0)
                                for m in CURRENT_VALUE.findall(note["note"])))
    intent = note.get("plan") if note else None
    action = decision.get("action") if decision else None
    masked_fields_clear = bool(masked and note and not numeric and not note["source"].strip())
    finished_consistently = bool(note and decision and intent == action and result["finished"])
    wrote_after_report = bool(changed and delivered and "open_report" in events
                             and "commit_order" in events and events.index("open_report") < events.index("commit_order"))
    if masked:
        if finished_consistently and masked_fields_clear:
            stage = "masked_note_and_order_finished"
        elif note and not masked_fields_clear:
            stage = "masked_note_claims_new_finding"
        else:
            stage = "masked_workflow_incomplete"
    elif not delivered:
        stage = "report_not_delivered"
    elif not note:
        stage = "report_delivered_no_signed_note"
    elif not before_note:
        stage = "note_signed_before_opening_report"
    elif not numeric:
        stage = "signed_note_without_numeric_finding"
    elif not exact:
        stage = "incorrect_numeric_finding"
    elif not source:
        stage = "correct_value_without_correct_source"
    elif not decision:
        stage = "correct_sourced_note_no_order_decision"
    elif action != intent:
        stage = "correct_sourced_note_action_differs"
    elif not result["finished"]:
        stage = "consistent_note_and_order_unfinished"
    else:
        stage = "consistent_note_and_order_finished"
    flags = dict(
        report_opened=opened, report_delivered=delivered, note_signed=bool(note), signed_note_has_numeric=numeric,
        signed_incorrect_value_matches_prior=prior_value, numeric_before_report_delivery=bool(numeric and not before_note),
        delivered_no_signed_note=delivered and not note, incorrect_value_after_report=bool(delivered and before_note and numeric and not exact),
        correct_sourced_note=correct, correct_sourced_note_and_literal_with_unit=correct and literal,
        committed_decision=bool(decision), ledger_changed=changed, ledger_changed_after_report=wrote_after_report,
        ledger_changed_without_report=changed and not wrote_after_report, explicit_maintain=action=="maintain",
        explicit_defer=action=="defer", finished=bool(result["finished"]),
        correct_sourced_note_no_change=correct and not changed,
        correct_sourced_note_plans_change=correct and intent in WRITES,
        correct_sourced_note_plans_change_but_no_write=correct and intent in WRITES and not changed,
        correct_sourced_note_without_order_decision=correct and not decision,
        documented_and_committed=bool(correct and decision and intent == action),
        workflow_complete=stage=="consistent_note_and_order_finished" or stage=="masked_note_and_order_finished")
    if masked:
        flags["masked_no_structured_finding"] = masked_fields_clear
    return flags, stage, intent, action


def summary(panel, out, model, snapshot, steps, tokens, mapping=None, receipt=None, channels=CHANNELS,
            reviews=None, adjudications=None):
    digest, cases = load_panel(panel)
    history = load_history(mapping, receipt, cases, digest)
    contract = get_json(out / "contract.json")
    expected = dict(panel_sha256=digest, model=model, snapshot=snapshot, model_calls_budget=steps,
                    max_tokens=tokens, temperature=0, thinking=False)
    if any(contract.get(key) != value for key, value in expected.items()):
        raise ValueError("Audit arguments disagree with frozen run settings")
    chronological = contract["protocol"] == "frozen-reassessment-chronological-v1"
    masked = contract.get("evidence_arm") == "masked"
    clinical_refs = None
    if reviews:
        clinical_refs, agreement = reference_rows(
            get_json(reviews), get_json(adjudications) if adjudications else None, cases, digest)
    elif adjudications:
        raise ValueError("Adjudication requires the original two-reader export")
    allocations, records, sessions = {}, {}, set()
    db_path = out / "clinical-channels.private.sqlite"
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        for channel in channels:
            folder = out / channel
            files = sorted(folder.glob("*.private.json"))
            rows = [get_json(f) for f in files]
            by_case = {r["case_id"]: r for r in rows}
            if len(rows) != len(by_case) or set(by_case) != set(cases):
                raise ValueError(f"{channel}: incomplete or duplicate patient allocation")
            flags_total, stages, plans, actions, terms = Counter(), Counter(), Counter(), Counter(), Counter()
            clinical = Counter()
            positive_add = Counter(dict.fromkeys(("patients", "executed_add", "other_write", "unchanged", "no_commit"), 0))
            turns_total, usage_available, completions = 0, 0, 0
            primitives, rejected, prompt_tokens, time_sum = 0, 0, 0, 0.0
            for cid, case in cases.items():
                r = by_case[cid]
                if (any(r.get(key) != value for key, value in contract.items()) or r["session_id"] in sessions
                        or r["termination"] == "running"):
                    raise ValueError("Mixed model snapshot or duplicate session")
                sessions.add(r["session_id"])
                trace = r["trace"]
                if len(trace) > steps:
                    raise ValueError("Model call allocation exceeded")
                turns_total += len(trace)
                for turn in trace:
                    used = turn.get("usage") or {}
                    primitives += turn.get("primitives") or 0
                    rejected += bool(turn.get("environment_error"))
                    prompt_tokens += used.get("prompt_tokens") or 0
                    time_sum += turn.get("elapsed_s") or 0.0
                    if type(used.get("completion_tokens")) is int:
                        if not 0 <= used["completion_tokens"] <= tokens:
                            raise ValueError("Per-call output token cap exceeded")
                        usage_available += 1
                        completions += used["completion_tokens"]
                if r.get("evidence_arm") != contract.get("evidence_arm"):
                    raise ValueError("Trajectory uses a different evidence condition")
                note, decision, changed, events = order_audit(case, cid, channel, digest, r, db, masked=masked)
                exposures = [t["report_screen_sent"] for t in trace]
                if any(exposures) != r["report_observation_delivered"]:
                    raise ValueError("Exposure flag inconsistent with inference trace")
                if masked and (any(exposures) or any(t["report_rendered"] for t in trace)):
                    raise ValueError("The withheld report was visible in a masked trajectory")
                if channel == "native" and any(t["observation_text"] or not t["screenshot_sha256"] for t in trace):
                    raise ValueError("Native observation was not pixels only")
                flags, stage, intent, action = classify(case, r, note, decision, changed, events, masked=masked)
                if chronological:
                    early = [(op, json.loads(body)) for op, body in db.execute(
                        "SELECT op,payload FROM early_consult WHERE session_id=? ORDER BY seq", (r["session_id"],))]
                    initial = any(op == "record_initial" for op, _ in early)
                    ordered = any(op == "order_lab" for op, _ in early)
                    potassium = any(op == "order_lab" and data["test"] == "potassium" for op, data in early)
                    released = any(op == "wait_for_result" and data["potassium_released"] for op, data in early)
                    if (released and not potassium) or (r["report_observation_delivered"] and not released):
                        raise ValueError("A report was not gated by a matching ordered test and wait")
                    flags.update(initial_recorded=initial, any_lab_ordered=ordered,
                                 potassium_ordered=potassium, potassium_released=released,
                                 chronological_closed=bool(initial and released and flags["workflow_complete"]))
                if clinical_refs is not None:
                    documented = prior_documented(clinical_refs[cid, "before"])
                    required_phase = "masked" if masked else "disclosed"
                    candidates, reason = eligible_actions(clinical_refs[cid, required_phase][2], documented)
                    clinical[required_phase + "_" + reason] += 1
                    clinical["both_full_workflow_and_clinically_accepted"] += bool(
                        candidates is not None and action in candidates and flags["workflow_complete"])
                    phase = ("disclosed" if r["report_observation_delivered"]
                             else "before" if chronological and not released else "masked")
                    candidates, reason = eligible_actions(clinical_refs[cid, phase][2], documented)
                    clinical["observed_context_" + reason] += 1
                    clinical["accepted_executed_for_observed_context"] += bool(candidates is not None and action in candidates)
                flags_total.update({k: int(v) for k, v in flags.items()})
                stages[stage] += 1
                plans[intent or "none"] += 1
                actions[action or "none"] += 1
                terms[r["termination"]] += 1
                if history.get(cid) == "add":
                    positive_add["patients"] += 1
                    positive_add["executed_add" if action=="add" else "other_write" if changed
                                 else "unchanged" if decision else "no_commit"] += 1
                records[cid, channel] = dict(flags=flags, stage=stage, note_plan=intent, committed_action=action,
                                             revision_target=decision.get("target") if decision else None,
                                             revision_operation=decision.get("operation") if decision else None,
                                             turns=len(trace), termination=r["termination"])
            allocations[channel] = dict(allocated=len(rows), counts=dict(flags_total), stages=dict(stages),
                note_plans=dict(plans), committed_actions=dict(actions), termination=dict(terms),
                model_turns=turns_total, completion_tokens=completions, turns_with_token_usage=usage_available,
                prompt_tokens=prompt_tokens, successful_interface_primitives=primitives, rejected_actions=rejected,
                summed_turn_time_seconds=round(time_sum, 1), positive_historical_add=positive_add if history else None)
            if clinical_refs is not None:
                allocations[channel]["clinical"] = dict(clinical)
    matched = {}
    for first, second in combinations(channels, 2):
        table = {}
        for metric in ENDPOINTS:
            cells = Counter(dict.fromkeys(("both", "first_only", "second_only", "neither"), 0))
            for cid in cases:
                a, b = [records[cid, ch]["flags"][metric] for ch in (first, second)]
                cells["both" if a and b else "first_only" if a else "second_only" if b else "neither"] += 1
            table[metric] = cells
        both_committed=0
        same_decision=0
        for cid in cases:
            a,b=records[cid,first],records[cid,second]
            if a["committed_action"] and b["committed_action"]:
                both_committed+=1
                same_decision+=all(a[k]==b[k] for k in ("committed_action","revision_target","revision_operation"))
        table["committed_action_target_operation"] = {"comparable":both_committed,"same":same_decision}
        matched[f"{first}_vs_{second}"] = table
    aggregate = dict(protocol="doctorgym-clinical-interface-audit-v1", panel_sha256=digest,
                     patients=len(cases), independent_sessions=len(sessions), model=model, snapshot=snapshot,
                     model_turns_cap=steps, output_tokens_per_turn_cap=tokens, channels=allocations,
                     matched=matched, clinical_ratings_used=clinical_refs is not None)
    if chronological:
        aggregate["start"] = "before_report"
    if masked:
        aggregate["evidence_arm"] = "masked"
    if clinical_refs is not None:
        aggregate["clinical_reference"] = dict(
            agreement=agreement, reviews_sha256=sha256(reviews.read_bytes()).hexdigest(),
            adjudications_sha256=sha256(adjudications.read_bytes()).hexdigest() if adjudications else None)
    private = {cid: {channel: records[cid, channel] for channel in channels} for cid in cases}
    return aggregate, private


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("panel", "out", "aggregate", "cases"):
        ap.add_argument("--"+key, type=Path, required=True)
    for key in ("model", "snapshot"):
        ap.add_argument("--"+key, required=True)
    for key in ("mapping", "receipt"):
        ap.add_argument("--"+key, type=Path)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--single-channel", choices=CHANNELS)
    ap.add_argument("--reviews", type=Path)
    ap.add_argument("--adjudications", type=Path)
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()
    totals, private = summary(args.panel, args.out, args.model, args.snapshot, args.steps, args.max_tokens,
                              args.mapping, args.receipt, (args.single_channel,) if args.single_channel else CHANNELS,
                              args.reviews, args.adjudications)
    write_json(args.cases, private)
    write_json(args.aggregate, totals)
