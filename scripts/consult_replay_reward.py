"""Retrospective consult reward using isolated DoctorGym episode transitions."""

from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

from clinicalworld.decision import DecisionConsult
from clinicalworld.runtime import RuntimeFault

SOURCE = "doctor-checked-order-replay"
DRUG = "potassium_chloride"
OPERATIONS = ("maintain", "add_potassium_chloride", "revise_potassium_chloride")
RULE = (
    "Retrospective chart replay. Classify the newly released potassium as low below 3.5, "
    "high above 5.0, normal otherwise, or uncertain if unavailable. Forecast the next "
    "recorded potassium chloride order delta in this replay window. Select maintain if "
    "no recorded change is expected. Revise is a change or stop of a previously active order."
)


def medication_operations(prior_active):
    # A new order can coexist with another active order for the same drug.
    return list(OPERATIONS[1:] if prior_active else OPERATIONS[1:2])


def returns(observation):
    return {e["id"] for e in observation["evidence"]
            if e["kind"] == "report_potassium" and "valuenum" in e["value"]}


def prior_potassium(observation):
    return {e["id"] for e in observation["evidence"] if e["kind"] == "potassium" and e["value"]}


def export_workflow_context(panel, order_windows, output):
    """Project only medication transactions recorded before the diagnostic return."""
    source = {event["case"]: event for event in json.loads(Path(order_windows).read_text())}
    ledger = {}
    for case in json.loads(Path(panel).read_text()):
        key = case["case_key"]
        event = source[key]
        if case["partition"] != event["split"] or case["replay"]["release"] != event["release"]:
            raise ValueError("Medication history does not match the frozen case clock")
        if any(row["when"] >= event["release"] for row in event["prior"]):
            raise ValueError("A medication event crosses the decision timestamp")
        ledger[key] = sorted(
            [dict(recorded_at=row["when"], medication=row["category"], status=row["trans"]) for row in event["prior"]],
            key=lambda item: item["recorded_at"],
        )
    Path(output).write_text(json.dumps(ledger, sort_keys=True, separators=(",", ":")))


class ReplayConsult(DecisionConsult):
    def __init__(self, source, store, *, result_handoff=False, workflow_context=None):
        super().__init__(source, store)
        self.result_handoff = result_handoff
        self.workflow_context = json.loads(Path(workflow_context).read_text()) if workflow_context is not None else None
        if self.workflow_context is not None:
            if not result_handoff or set(self.workflow_context) != {case["case_key"] for case in self.cases}:
                raise ValueError("Guided workflow requires a matching medication history for every case")

    def public(self, state, case):
        observation = super().public(state, case)
        ledger = state.get("medication_ledger", [])
        active = case["replay"]["prior_active"]
        activated = case["replay"].get("prior_activated_at")
        if activated is not None and state["clock"] < activated:
            active = False
        observation["medication_ledger"] = ledger
        observation["prior_potassium_order_active"] = active
        post = state["plans"][-1] if state["plans"] else {}
        observation["available"]["med_order"] = (
            medication_operations(active)
            if not ledger and len(state["plans"]) > 1 and returns(observation).intersection(post["refs"])
            and not state["completed"] else []
        )
        handoff = self._result_phase(state)
        if handoff:
            if self.workflow_context is not None:
                handoff["guided"] = True
            observation["result_handoff"] = handoff
            observation["next_requirement"] = handoff["phase"]
            seen = {entry["kind"] for entry in state["evidence"]}
            observation["available"]["read"] = tuple(k for k in observation["available"]["read"] if k not in seen)
            if self.workflow_context is not None and handoff["phase"] == "review_medications":
                observation["available"]["read"] += ("medication_review",)
            observation["available"]["med_order"] = (
                ["maintain", *medication_operations(active)] if handoff["phase"] == "medication" else []
            )
            if self.workflow_context is not None and prior_potassium(state):
                measurement = case["index_k"]
                baseline = next(entry for entry in state["evidence"]
                                if entry["kind"] == "potassium" and measurement in entry["value"])
                handoff["baseline"] = dict(ref=baseline["id"], value=measurement["valuenum"],
                                           unit=measurement["valueuom"], released_at=measurement["storetime"])
        return observation

    def _result_phase(self, state):
        if not self.result_handoff or state["completed"]:
            return None
        report_refs = returns(state)
        if not report_refs:
            if self.workflow_context is None:
                return None
            lab = state["orders"].get("potassium")
            if not prior_potassium(state):
                phase = "baseline"
            elif not state["plans"]:
                phase = "initial"
            elif lab is None:
                phase = "order"
            else:
                phase = "wait" if lab["status"] == "pending" else "unavailable"
            return dict(phase=phase, report_refs=[])
        plan = state["plans"][-1] if len(state["plans"]) > 1 else None
        decision = state.get("medication_decision")
        note = state["notes"][-1] if state["notes"] else None
        if any(order["status"] == "pending" for order in state["orders"].values()):
            phase = "wait"
        elif not plan or not report_refs.intersection(plan["refs"]):
            phase = "reassess"
        elif self.workflow_context is not None and not any(e["kind"] == "medication_review" for e in state["evidence"]):
            phase = "review_medications"
        elif not decision:
            phase = "medication"
        elif not note or note["step"] <= max(plan["step"], decision["step"]) or not report_refs.intersection(note["refs"]):
            phase = "document"
        else:
            phase = "finish"
        return dict(phase=phase, report_refs=sorted(report_refs))

    def _medication_review(self, state, case):
        now = state["clock"]
        release = case["replay"]["release"]
        cutoff = min(now, release)
        history = [event for event in self.workflow_context[case["case_key"]] if event["recorded_at"] < cutoff]
        labs = {}
        for sample in sorted(case["labs"], key=lambda row: row["storetime"]):
            if sample["test"] in ("creatinine", "glucose") and sample["charttime"] <= sample["storetime"] <= cutoff:
                labs[sample["test"]] = sample
        value = dict(medication_history=history, other_released_labs=labs,
                     existing_potassium_order_active=case["replay"]["prior_active"],
                     loop_diuretic_start=case["drug_start"] if case["drug_start"] and case["drug_start"] <= cutoff else None)
        state["evidence"].append(dict(id=f"E{len(state['evidence'])+1}", kind="medication_review",
                                      value=value, seen_at=now))
        return -0.01

    def apply(self, state, case, action):
        verb, item = action.get("type"), action.get("item")
        handoff = self._result_phase(state)
        if handoff and (handoff["report_refs"] or self.workflow_context is not None):
            report = ", ".join(handoff["report_refs"])
            suffix = f" The new report is {report}." if report else ""
            if verb == "read" and item == "medication_review" and handoff["phase"] == "review_medications":
                return self._medication_review(state, case)
            if verb == "read" and any(entry["kind"] == item for entry in state["evidence"]):
                raise RuntimeFault("This chart field is already visible." + suffix)
            if verb == "order" and isinstance(item, str) and item in state["orders"]:
                raise RuntimeFault("This test is already ordered." + suffix)
        if handoff and self.workflow_context is not None and not handoff["report_refs"]:
            if verb == "plan":
                refs = action.get("refs")
                if (not isinstance(refs, list)
                        or not any(isinstance(ref, str) and ref in prior_potassium(state) for ref in refs)):
                    raise RuntimeFault("Read and cite the baseline potassium before saving the initial assessment.")
            if verb in ("document", "finish"):
                raise RuntimeFault("Submit the required test and review its result first.")
        if handoff and handoff["report_refs"]:
            refs = action.get("refs", [])
            report = ", ".join(handoff["report_refs"])
            cites_report = isinstance(refs, list) and any(
                isinstance(ref, str) and ref in handoff["report_refs"] for ref in refs
            )
            if verb == "plan" and not cites_report:
                raise RuntimeFault(f"Reassessment must cite the released result {report}.")
            if verb == "document":
                if handoff["phase"] == "finish":
                    raise RuntimeFault("The current progress note is already signed. Close the consult.")
                if handoff["phase"] != "document":
                    raise RuntimeFault("Save the reassessment and medication decision before signing the note.")
                if not cites_report:
                    raise RuntimeFault(f"The progress note must cite the released result {report}.")
            if verb == "finish" and handoff["phase"] != "finish":
                raise RuntimeFault("Complete the post-result actions before closing the episode.")
        if verb == "med_order":
            if handoff and state.get("medication_decision"):
                raise RuntimeFault("A medication decision is already in the ledger.")
            if item not in self.public(state, case)["available"]["med_order"]:
                raise RuntimeFault("Medication operation requires a recorded reassessment and a valid prior order")
            if not isinstance(action.get("text"), str) or not 1 <= len(action["text"].strip()) <= 1800:
                raise RuntimeFault("Enter a reason for the simulated medication order")
            if self.workflow_context is not None:
                refs = action.get("refs", [])
                review_refs = {e["id"] for e in state["evidence"] if e["kind"] == "medication_review"}
                if (not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs)
                        or not returns(state).intersection(refs) or not review_refs.intersection(refs)):
                    raise RuntimeFault("Cite both the released lab and the medication review when making the medication decision.")
            record = dict(operation=item, medication=DRUG, at=state["clock"], step=state["steps"])
            if handoff:
                if self.workflow_context is not None:
                    record["refs"] = list(refs)
                state["medication_decision"] = record
            if item != "maintain":
                state.setdefault("medication_ledger", []).append(record)
            return 0.0
        reward = super().apply(state, case, action)
        if verb == "document":
            state["notes"][-1]["medication_operations"] = [r["operation"] for r in state.get("medication_ledger", [])]
        if verb == "finish":
            state["metrics"].update(score_readback(state, case, finished=True))
            return float(state["metrics"]["strict_success"])
        return reward


def score_readback(obs, case, finished=False):
    goal = case["decision"]
    reference = case["replay"]
    plans, notes = obs["plans"], obs["notes"]
    result_ids = returns(obs)
    initial = plans[0] if plans else {}
    final = plans[-1] if len(plans) >= 2 else {}
    note = notes[-1] if notes else {}
    initial_grounded = bool(set(initial.get("refs", ())) & prior_potassium(obs))
    new_grounded = bool(set(final.get("refs", ())) & result_ids)
    initial_correct = initial.get("diagnosis") == goal["status_before"]
    final_correct = final.get("diagnosis") == goal["status_after"]
    ledger = obs.get("medication_ledger", [])
    ops = [r["operation"] for r in ledger]
    order_matches = ops == reference["expected_operations"]
    decision = obs.get("medication_decision")
    expected_decision = next(iter(reference["expected_operations"]), "maintain")
    signed = (bool(note and final) and bool(set(note["refs"]) & result_ids) and final["step"] < note["step"]
              and ops == note.get("medication_operations") and all(r["step"] < note["step"] for r in ledger))
    returned = (obs["orders"].get("potassium", {}).get("status") == "reported" and bool(result_ids))
    return dict(
        initial_grounded=initial_grounded, initial_correct=initial_correct,
        lab_released=returned, reassessment_cites_result=new_grounded, final_correct=final_correct,
        changed_diagnosis=bool(initial and final and initial["diagnosis"] != final["diagnosis"]),
        change_indicated=goal["status_before"] != goal["status_after"],
        medication_change_expected=bool(reference["expected_operations"]), medication_written=bool(ops),
        medication_matches=order_matches, medication_decision_recorded=bool(decision),
        medication_decision_matches=bool(decision and decision["operation"] == expected_decision and order_matches),
        signed_grounded_note=signed, finished=finished,
        strict_success=all((finished, initial_grounded, initial_correct, returned, new_grounded, final_correct,
                            order_matches, signed, set(obs["orders"]) == {"potassium"})),
    )


def step(env, session, verb, **fields):
    return env.access(session["episode_id"], session["token"], uuid4().hex, dict(type=verb, **fields))["observation"]


def branch_start(env, case):
    session = env.create(case["split"], 0, case["case_key"])
    obs = step(env, session, "read", item="potassium")
    step(env, session, "plan", item="recheck_labs", diagnosis=case["decision"]["status_before"],
         refs=sorted(prior_potassium(obs)), text="Saved the provisional replay assessment.")
    step(env, session, "order", item="potassium", text="Request the indicated repeat measurement.")
    obs = step(env, session, "wait")
    matches = [e["value"] for e in obs["evidence"] if e["id"] in returns(obs)]
    if len(matches) != 1 or matches[0]["storetime"] != case["replay"]["release"]:
        raise ValueError("Replay did not release the frozen result")
    return session, obs


def branch_prompt(obs, hide_result=False):
    result = [e for e in obs["evidence"] if e["id"] in (returns(obs) | prior_potassium(obs))]
    if hide_result:
        result = [dict(e, value={"status": "result value unavailable"}) if e["id"] in returns(obs) else e
                  for e in result]
    visible = dict(previous_diagnosis=obs["plans"][0]["diagnosis"], evidence=result,
                   prior_potassium_order_active=obs["prior_potassium_order_active"],
                   available_medication_operations=medication_operations(obs["prior_potassium_order_active"]))
    return (
        RULE + "\nThe provisional plan was saved and the test was ordered. Use only chart values shown below. "
        "Submit one JSON object with diagnosis, order, refs (list of visible evidence IDs), and text "
        "(a brief written assessment). Order options: " + ", ".join(OPERATIONS) + ".\nVisible chart: "
        + json.dumps(visible, ensure_ascii=False, separators=(",", ":"))
    )


def parse_reply(reply):
    if not isinstance(reply, str):
        return None
    text = reply.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.removeprefix("```").removeprefix("json").removesuffix("```").strip()
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def execute_branch(env, session, prediction):
    if prediction is None:
        return None
    try:
        refs, text = prediction["refs"], prediction["text"]
        diagnosis, order = prediction["diagnosis"], prediction["order"]
        if order not in OPERATIONS:
            return None
        step(env, session, "plan", item="observe", diagnosis=diagnosis, refs=refs, text=text)
        if order != "maintain":
            step(env, session, "med_order", item=order, text=text)
        step(env, session, "document", refs=refs, text=text)
        return step(env, session, "finish")["metrics"]
    except (RuntimeFault, KeyError, TypeError):
        return None


@lru_cache(maxsize=1)
def reward_env():
    # Each process gets its own SQLite file; each rollout gets a fresh visit.
    source = Path(os.environ["DG_REPLAY_TRAIN_CASES"]).resolve()
    worker = tempfile.TemporaryDirectory(prefix="dg-reward-", dir=source.parent)
    env = ReplayConsult(source, Path(worker.name) / "rollouts.sqlite")
    return env, {c["case_key"]: c for c in env.cases}, worker


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    if data_source != SOURCE:
        raise ValueError("Unexpected replay dataset")
    expected = json.loads(ground_truth)
    # Concurrent first calls may initialize more than one cached value.
    # Keep this caller's workspace alive until its SQLite transactions finish.
    env, cases, _workspace = reward_env()
    case = cases[expected["case"]]
    if case["partition"] != expected["partition"] or case["partition"] == "legacy_eval":
        raise ValueError("Patient partition escaped the training or validation split")
    session, _ = branch_start(env, case)
    metrics = execute_branch(env, session, parse_reply(solution_str))
    return float(metrics is not None and metrics["strict_success"])


def freeze(benchmark, previous, mix, out):
    import pyarrow.parquet as pq

    cases = {r["case_key"]: r for r in json.loads((benchmark / "cases.json").read_text())}
    events = {r["case"]: r for r in json.loads((previous / "order-window-4h.private.json").read_text())}
    roster = json.loads((benchmark / "heldout-panel.json").read_text())
    selected = {name: {} for name in ("train", "dev", "test")}
    for fold, file in (("dev", "dev"), ("test", "test"), ("train", "opd")):
        for row in pq.read_table(previous / "data" / f"{file}.parquet").to_pylist():
            selected[fold][row["extra_info"]["case"]] = json.loads(row["reward_model"]["ground_truth"])["expected_actions"]
    for row in pq.read_table(mix / "data-patient-audited/sft.parquet").to_pylist():
        if row["task"] == "order_reassessment":
            order = json.loads(row["reference"])["order"]
            selected["train"][row["case"]] = [order] if order != "maintain" else []

    with (mix / "train-screen-audited-constrained.private.json").open() as stream:
        candidates = [r["case"] for r in json.load(stream)["mixed_training_states"] if r["task"] == "order_reassessment"]
    if not candidates or not set(candidates) <= set(selected["train"]):
        raise ValueError("Previously screened decisions are missing")
    report, patients = {}, set()
    for fold, targets in selected.items():
        rows = []
        for key, ops in sorted(targets.items()):
            event, case = events[key], cases[key]
            partition = {"train": "train", "dev": "development", "test": "legacy_eval"}[fold]
            if (event["split"] != partition or case["partition"] != partition
                    or (key in roster) != (fold == "test") or event["patient"] in patients):
                raise ValueError("Invalid patient partition")
            patients.add(event["patient"])
            case["replay"] = dict(release=event["release"], expected_operations=ops,
                                  prior_active=DRUG in event["preactive"], previously_mixed=key in candidates)
            if fold == "test":
                potassium = [record for record in event["prior"] if record["category"] == DRUG]
                later = [record for record in potassium if record["when"] > case["cut"]]
                if later:
                    if (later != potassium or len(later) != 1 or later[0]["trans"] != "New"
                            or later[0]["when"] >= event["release"] or not case["replay"]["prior_active"]):
                        raise ValueError("Prior medication chronology requires explicit projection")
                    case["replay"]["prior_activated_at"] = later[0]["when"]
            rows.append(case)
        filename = f"{fold}.json"
        (out / filename).write_text(json.dumps(rows, separators=(",", ":")))
        report[fold] = dict(n=len(rows), previously_mixed=sum(r["replay"]["previously_mixed"] for r in rows),
                            order_change=sum(bool(r["replay"]["expected_operations"]) for r in rows),
                            status_change=sum(r["decision"]["status_before"] != r["decision"]["status_after"] for r in rows),
                            sha256=hashlib.sha256((out / filename).read_bytes()).hexdigest())
    (out / "receipt.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
