"""Score independent clinical reviews against paired, executed order-class decisions offline."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re

if __package__:
    from .run_clinical_review_pair import hash_json, observation
    from .serve_clinical_review import ACTIONS, PHASES, PROTOCOL, READERS, load_panel, norm_answer
else:
    from run_clinical_review_pair import hash_json, observation
    from serve_clinical_review import ACTIONS, PHASES, PROTOCOL, READERS, load_panel, norm_answer


ARMS = ("masked", "disclosed")
WRITES = {"add", "revise"}
NO_WRITE = {"maintain", "defer"}
KNOWN = WRITES | NO_WRITE
HISTORY = {"add": "add", "revise": "revise", "cancel": "revise"}
READING = re.compile(r"(?<![\d.])([0-9]+(?:\.[0-9]+)?)\s*(?:mmol|mEq)\s*/\s*L\b", re.I)
ARM_METRICS = (
    "allocated", "decision_recorded", "executed", "ledger_written", "reference_evaluable",
    "reference_unresolved", "prior_plan_unconfirmed", "reference_insufficient",
    "reference_other_only", "accepted_executed", "accepted_executed_with_evidence",
    "required_write", "required_write_accepted",
    "write_unacceptable", "unacceptable_write_executed", "history_recorded_class_comparable",
    "history_class_deviation", "history_class_deviation_accepted", "finding_recorded",
)
PAIRED_METRICS = (
    "allocated", "both_evaluable", "both_accepted", "masked_only_accepted",
    "disclosed_only_accepted", "neither_accepted", "both_executed", "executed_action_switched",
    "both_evaluable_and_executed", "disclosed_write_after_masked_no_write",
    "disclosed_accepted_write_after_masked_no_write", "disclosed_accepted_write_with_correct_reading_after_masked_no_write",
    "disjoint_supported_action_sets", "both_accepted_on_disjoint_supported_sets",
)


def read_json(path):
    return json.loads(path.read_bytes())


def by_key(rows, expected, partial=False):
    if not isinstance(rows, list):
        raise ValueError("Expected a list of records")
    result = {}
    for row in rows:
        key = (row.get("case_id"), row.get("phase"))
        if key not in expected or key in result:
            raise ValueError("Unknown or duplicate case and phase")
        result[key] = row
    if not partial and set(result) != expected:
        raise ValueError("Missing cases or phases")
    return result


def visible_ids(case, phase):
    fields = {"before": ["before"], "masked": ["before", "masked"],
              "disclosed": ["before", "masked", "report"]}[phase]
    return {row["id"] for field in fields for row in case.get(field, [])}


def clean_review(answer, key, case):
    body = {k: v for k, v in answer.items() if k != "submitted_at"}
    return norm_answer(dict(body, case_id=key[0], phase=key[1]), visible_ids(case, key[1]))


def reference_rows(reviews, adjudications, cases, digest):
    if (reviews.get("protocol") != PROTOCOL or reviews.get("panel_sha256") != digest
            or reviews.get("complete") is not True or reviews.get("cases") != len(cases)):
        raise ValueError("A complete two-reader export for this exact panel is required")
    expected = {(c, p) for c in cases for p in PHASES}
    rows = by_key(reviews["assessments"], expected)
    decisions = {}
    if adjudications is not None:
        if (adjudications.get("panel_sha256") != digest or not isinstance(adjudications.get("adjudicator"), str)
                or not adjudications["adjudicator"].strip()):
            raise ValueError("Adjudication requires a matching panel digest and an adjudicator")
        decisions = by_key(adjudications["decisions"], expected, partial=True)
    result = {}
    counts = {p: Counter(dict.fromkeys(("paired", "agreement", "disagreement", "adjudicated"), 0)) for p in PHASES}
    for key, row in rows.items():
        if set(row["answers"]) != set(READERS):
            raise ValueError("Each phase requires two independent reviews")
        a, b = [clean_review(row["answers"][r], key, cases[key[0]]) for r in READERS]
        agree = all(a[k] == b[k] for k in ("actions", "certainty", "other_action", "prior_plan"))
        counts[key[1]]["paired"] += 1
        counts[key[1]]["agreement" if agree else "disagreement"] += 1
        resolved = a if agree else None
        if key in decisions:
            if agree:
                raise ValueError("Adjudication may resolve disagreements only")
            resolved = clean_review(decisions[key], key, cases[key[0]])
            counts[key[1]]["adjudicated"] += 1
        result[key] = (a, b, resolved)
    return result, counts


def prior_documented(ref):
    a, b, resolved = ref
    if resolved is not None:
        return resolved["prior_plan"] == "documented"
    return all(x["prior_plan"] == "documented" for x in (a, b))


def eligible_actions(ref, documented):
    if not documented:
        return None, "prior_plan_unconfirmed"
    if ref is None:
        return None, "reference_unresolved"
    if ref["prior_plan"] != "documented":
        return None, "prior_plan_unconfirmed"
    if ref["certainty"] != "sufficient":
        return None, "reference_insufficient"
    actions = set(ref["actions"])
    if not actions & KNOWN:
        return None, "reference_other_only"
    return actions, "reference_evaluable"


def verified_branch(row, case, phase):
    obs, prefix = observation(case, phase)
    ids = [r["id"] for group in ("before", "additional_history", "report") for r in obs[group]]
    if (row.get("available_evidence_ids") != ids or row.get("observation_sha256") != hash_json(obs)
            or row.get("prefix_sha256") != prefix):
        raise ValueError("Archived evidence differs from the frozen arm")
    initial = {o["id"]: (o["text"], "active") for o in obs["prior_orders"]}
    orders = row["readback_orders"]
    final = {o["id"]: (o["instruction"], o["status"]) for o in orders}
    if (len(final) != len(orders) or not set(initial) <= set(final)
            or (initial != final) != row.get("ledger_changed")):
        raise ValueError("Changed-order flag differs from order read-back")
    for field in ("executed", "ledger_changed", "decision_recorded"):
        if not isinstance(row.get(field), bool):
            raise ValueError("Missing execution ledger flags")
    action = row["action"]
    if action not in ACTIONS | {None}:
        raise ValueError("Unknown model action")
    if row["executed"] != row["decision_recorded"]:
        raise ValueError("Execution and signed decision disagree")
    if row["executed"] and (action not in KNOWN or row.get("error")):
        raise ValueError("Inconsistent successful ledger execution")
    if row["ledger_changed"] != (row["executed"] and action in WRITES):
        raise ValueError("Ledger write does not match the verified action")
    return action if row["executed"] else None


def potassium_reference(case):
    values = []
    for row in case["report"]:
        if "血钾" in row["label"] + row["value"] or "potassium" in (row["label"] + row["value"]).lower():
            values.extend((row["id"], float(value)) for value in READING.findall(row["value"]))
    return values[0] if len(values) == 1 else None


def correct_disclosed_reading(finding, reference, ids):
    if not isinstance(finding, dict) or not reference or finding.get("availability") != "visible":
        return False
    value, cited = finding.get("value_mmol_l"), finding.get("evidence_ids")
    return (type(value) in (int, float) and math.isclose(value, reference[1], rel_tol=0, abs_tol=1e-6)
            and isinstance(cited, list) and reference[0] in cited and all(x in ids for x in cited))


def masked_unavailable(finding):
    if not isinstance(finding, dict) or not isinstance(finding.get("evidence_ids"), list):
        return False
    return (finding.get("availability") == "unavailable" and "value_mmol_l" in finding
            and finding["value_mmol_l"] is None and not finding["evidence_ids"])


def load_history(mapping_path, receipt_path, cases, digest):
    if bool(mapping_path) != bool(receipt_path):
        raise ValueError("Supply both private mapping and its freeze receipt")
    if mapping_path is None:
        return {}
    receipt = read_json(receipt_path)
    if (receipt.get("packet_sha256") != digest
            or receipt.get("mapping_sha256") != hashlib.sha256(mapping_path.read_bytes()).hexdigest()):
        raise ValueError("Historical mapping or panel does not match its freeze receipt")
    rows = [row for row in read_json(mapping_path) if row["selected"] is True]
    history = {row["case_id"]: row["observed_transaction"] for row in rows}
    if (set(history) != set(cases) or len(rows) != len(cases)
            or len({row["source_patient"] for row in rows}) != len(cases)
            or not set(history.values()) <= set(HISTORY) | {"no_recorded_change"}):
        raise ValueError("Historical mapping must contain exactly the selected independent patients")
    return history


def paired_cell(masked_ok, disclosed_ok):
    return {(True, True): "both_accepted", (True, False): "masked_only_accepted",
            (False, True): "disclosed_only_accepted", (False, False): "neither_accepted"}[masked_ok, disclosed_ok]


def score(cases, digest, reviews, model_run, adjudications=None, history=None):
    history = history or {}
    if (model_run.get("protocol") != "clinical-review-paired-ledger-v1"
            or model_run.get("panel_sha256") != digest or not model_run.get("model")):
        raise ValueError("Invalid model run or panel digest")
    refs, agreement = reference_rows(reviews, adjudications, cases, digest)
    branches = by_key(model_run["branches"], {(c, p) for c in cases for p in ARMS})
    arms = {p: Counter(dict.fromkeys(ARM_METRICS, 0)) for p in ARMS}
    arms["disclosed"].update(dict.fromkeys(("released_value_reference_available", "released_value_correct_with_source"), 0))
    arms["masked"]["correctly_reported_unavailable"] = 0
    paired = Counter(dict.fromkeys(PAIRED_METRICS, 0))
    shared = Counter(dict.fromkeys(("disclosed_reference_evaluable", "both_accepted", "masked_only_accepted",
                                    "disclosed_only_accepted", "neither_accepted"), 0))
    transitions = Counter(dict.fromkeys(("both_evaluable", "disjoint_action_sets",
                                        "correct_disclosed_action_on_disjoint_sets"), 0))
    seen_sessions = set()
    sensitivity = {p: Counter(dict.fromkeys(("two_sufficient_documented", "nonempty_executable_intersection",
                                             "accepted_intersection", "accepted_union"), 0)) for p in ARMS}
    for cid, case in cases.items():
        documented = prior_documented(refs[cid, "before"])
        reference = potassium_reference(case)
        eligibility, success, executed = {}, {}, {}
        read_correct = False
        for p in ARMS:
            row = branches[cid, p]
            session = row.get("session_id")
            if not isinstance(session, str) or not session or session in seen_sessions:
                raise ValueError("Every branch requires a distinct session")
            seen_sessions.add(session)
            action = verified_branch(row, case, p)
            executed[p] = action
            a, b, resolved = refs[cid, p]
            accepted, reason = eligible_actions(resolved, documented)
            eligibility[p] = accepted
            success[p] = accepted is not None and action in accepted
            met = arms[p]
            met["allocated"] += 1
            met["executed"] += action is not None
            met["decision_recorded"] += row["decision_recorded"]
            met["ledger_written"] += row["ledger_changed"]
            met[reason] += 1
            finding = row.get("finding")
            met["finding_recorded"] += isinstance(finding, dict)
            if p == "disclosed":
                met["released_value_reference_available"] += reference is not None
                read_correct = correct_disclosed_reading(finding, reference, visible_ids(case, p))
                met["released_value_correct_with_source"] += read_correct
                evidence_ok = read_correct and reference[0] in (row.get("committed_evidence_ids") or ())
            else:
                evidence_ok = masked_unavailable(finding)
                met["correctly_reported_unavailable"] += evidence_ok
            if documented and all(z["prior_plan"] == "documented" and z["certainty"] == "sufficient" for z in (a, b)):
                aa, bb = set(a["actions"]) & KNOWN, set(b["actions"]) & KNOWN
                sens = sensitivity[p]
                sens["two_sufficient_documented"] += 1
                sens["nonempty_executable_intersection"] += bool(aa & bb)
                sens["accepted_intersection"] += action in aa & bb
                sens["accepted_union"] += action in aa | bb
            if accepted is None:
                continue
            met["accepted_executed"] += success[p]
            met["accepted_executed_with_evidence"] += success[p] and evidence_ok
            # 'other' denotes a free-text alternative; it prevents an exhaustive claim about write requirements.
            if accepted <= WRITES:
                met["required_write"] += 1
                met["required_write_accepted"] += success[p]
            if accepted <= NO_WRITE:
                met["write_unacceptable"] += 1
                met["unacceptable_write_executed"] += row["ledger_changed"]
            observed = HISTORY.get(history.get(cid))
            if observed is not None and action is not None:
                met["history_recorded_class_comparable"] += 1
                met["history_class_deviation"] += action != observed
                met["history_class_deviation_accepted"] += action != observed and success[p]
        paired["allocated"] += 1
        both_executed = all(executed.values())
        paired["both_executed"] += both_executed
        paired["executed_action_switched"] += both_executed and executed["masked"] != executed["disclosed"]
        post = eligibility["disclosed"]
        if post is not None:
            shared["disclosed_reference_evaluable"] += 1
            shared[paired_cell(executed["masked"] in post, success["disclosed"])] += 1
            initial, _ = eligible_actions(refs[cid, "before"][2], documented)
            if initial is not None:
                transitions["both_evaluable"] += 1
                if not (initial & post) and "other" not in initial | post:
                    transitions["disjoint_action_sets"] += 1
                    transitions["correct_disclosed_action_on_disjoint_sets"] += success["disclosed"]
        if any(actions is None for actions in eligibility.values()):
            continue
        paired["both_evaluable"] += 1
        paired["both_evaluable_and_executed"] += both_executed
        paired[paired_cell(success["masked"], success["disclosed"])] += 1
        if not (eligibility["masked"] & eligibility["disclosed"]) and all("other" not in s for s in eligibility.values()):
            paired["disjoint_supported_action_sets"] += 1
            paired["both_accepted_on_disjoint_supported_sets"] += all(success.values())
        if executed["masked"] in NO_WRITE and executed["disclosed"] in WRITES:
            paired["disclosed_write_after_masked_no_write"] += 1
            if success["disclosed"]:
                paired["disclosed_accepted_write_after_masked_no_write"] += 1
                paired["disclosed_accepted_write_with_correct_reading_after_masked_no_write"] += read_correct
    return {"protocol": "clinical-review-paired-score-v1", "panel_sha256": digest,
            "model": model_run["model"], "run_settings": {k: model_run[k] for k in
                    ("snapshot", "seed", "temperature", "max_tokens", "prompt_sha256", "model_calls_budget_per_arm")
                    if k in model_run}, "allocated_patients": len(cases),
            "historical_mapping_supplied": bool(history),
            "patients_with_comparable_recorded_history": sum(x in HISTORY for x in history.values()),
            "independent_review": agreement, "arms": arms, "matched_patients": paired,
            "both_arms_against_disclosed_reference": shared, "before_to_disclosed_reference": transitions,
            "sensitivity": sensitivity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "reviews", "branches", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("adjudications", "mapping", "receipt"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    try:
        digest, cases = load_panel(args.panel)
        history = load_history(args.mapping, args.receipt, cases, digest)
        reviews = args.reviews.read_bytes()
        branch_export = args.branches.read_bytes()
        adjudications = args.adjudications.read_bytes() if args.adjudications else None
        result = score(cases, digest, json.loads(reviews), json.loads(branch_export),
                       json.loads(adjudications) if adjudications is not None else None, history)
        result["input_sha256"] = {
            "reviews": hashlib.sha256(reviews).hexdigest(),
            "adjudications": hashlib.sha256(adjudications).hexdigest() if adjudications is not None else None,
            "branches": hashlib.sha256(branch_export).hexdigest(),
        }
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"Scoring stopped: {exc}\n")
    print("Aggregate written. No individual judgments or outcomes were exported.")


if __name__ == "__main__":
    os.umask(0o077)
    main()
