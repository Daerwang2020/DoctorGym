"""Compare closed-loop clinical choices after routing the fixed consult operations."""

import argparse
from collections import Counter
from datetime import datetime
from functools import partial
import hashlib
import json
import os
from pathlib import Path

import consult_replay_reward as replay
import multitask_posttrain as train


def elapsed(start, end):
    return round((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 60)


def medication_chart(obs):
    baseline = obs["result_handoff"]["baseline"]
    result = next(e["value"] for e in obs["evidence"] if e["id"] in replay.returns(obs))
    review = next(e["value"] for e in obs["evidence"] if e["kind"] == "medication_review")
    orders = [event for event in review["medication_history"] if event["medication"] == replay.DRUG]
    return {
        "baseline": baseline["value"],
        "repeat": result["valuenum"],
        "change": round(result["valuenum"] - baseline["value"], 3),
        "minutes_between_results": elapsed(baseline["released_at"], result["storetime"]),
        "prior_order_active": obs["prior_potassium_order_active"],
        "prior_order_events": [
            {"minutes_before_repeat": elapsed(e["recorded_at"], result["storetime"]), "status": e["status"]}
            for e in orders
        ],
        "other_released_labs": {key: e["valuenum"] for key, e in review["other_released_labs"].items()},
    }


def train_examples():
    env, cases, owner = train.reward_environment("train")
    examples = []
    for case in cases.values():
        for phase, _, obs in train.grades(env, case):
            if phase == "medication":
                examples.append((medication_chart(obs), train.order_reference(case)))
                break
    return examples


def example_distance(query, other):
    return (query["prior_order_active"] != other["prior_order_active"],
            abs(query["repeat"] - other["repeat"]),
            abs(query["change"] - other["change"]),
            abs(query["minutes_between_results"] - other["minutes_between_results"]))


def clinical_choice(obs, stage, prompt, schema, *, endpoint, model, mode, examples, administrations):
    if stage == "medication" and mode in ("chart", "train_examples", "administrations"):
        chart = medication_chart(obs)
        prompt += (
            "\n\nThis projection contains only facts already available at the decision time. "
            "Distinguish no new order, a new transaction, and a revision of an existing order.\n"
            + train.workflow.json_text(chart)
        )
        if mode == "train_examples":
            demonstrations = []
            for outcome in schema["order"]:
                matches = [other for other, label in examples if label == outcome]
                if matches:
                    nearest = min(matches, key=partial(example_distance, chart))
                    demonstrations.append(dict(chart=nearest, recorded_order=outcome))
            prompt += (
                "\n\nEach example is from a separate training admission. Compare the chart, trend and active order. "
                "Predict the order for the current case only.\n" + train.workflow.json_text(demonstrations)
            )
    if stage == "medication" and mode.startswith("administrations"):
        prompt += (
            "\n\nMedication administration records charted before the repeat result. "
            "Use the administration status and documented dose to distinguish prior doses from "
            "pending orders. An empty list indicates that this source supplied no qualifying entry.\n"
            + train.workflow.json_text(administrations)
        )
    return train.model_choice(endpoint, model, prompt, schema)


def summarize(rows):
    totals = Counter()
    confusion = {op: Counter() for op in replay.OPERATIONS}
    for row in rows:
        events, metrics = row["events"], row["metrics"]
        expected = row["expected"]
        submitted = [event["proposed"] for event in events if event["stage"] == "medication" and not event["error"]]
        totals.update(
            initial_correct=metrics["initial_correct"], final_correct=metrics["final_correct"],
            reached_medication=any(event["stage"] == "medication" for event in events),
            med_committed=metrics["medication_decision_recorded"], med_correct=metrics["medication_decision_matches"],
            correct_changes=metrics["medication_change_expected"] and metrics["medication_decision_matches"],
            false_changes=not metrics["medication_change_expected"] and metrics["medication_written"],
            changed_expected=metrics["medication_change_expected"],
            maintain_expected=not metrics["medication_change_expected"],
            finished=metrics["finished"], strict=metrics["strict_success"],
            model_calls=sum(event["actor"] == "model" for event in events),
            routed_actions=sum(event["actor"] == "workflow" for event in events),
        )
        confusion[expected][submitted[-1] if submitted and submitted[-1] in replay.OPERATIONS else "no_submission"] += 1
    return dict(n=len(rows), **totals, confusion=confusion)


def verify(data, endpoint, model, output, administration_path=None):
    os.environ["DG_DATA"] = str(data)
    manifest = json.loads((data / "manifest.json").read_text())
    for name, digest in manifest["sha256"].items():
        if train.workflow.file_hash(data / name) != digest:
            raise ValueError(f"Frozen input changed: {name}")
    env, cases, _owner = train.reward_environment("dev")
    report = dict(protocol=train.ROUTED_PROTOCOL, dev_sha256=manifest["sha256"]["dev.parquet"],
                  train_bank_sha256=hashlib.sha256((data / "train-cases.private.json").read_bytes()).hexdigest(),
                  budget=16, model=model, arms={})
    modes = ("direct", "chart", "train_examples")
    administrations = {}
    if administration_path:
        evidence = json.loads(administration_path.read_text())
        administrations = evidence["cases"]["dev"]
        if evidence["dev_sha256"] != report["dev_sha256"] or set(administrations) != set(cases):
            raise ValueError("Medication administration evidence is out of scope")
        report["administration_evidence"] = {"coverage": evidence["coverage"],
                                             "sha256": train.workflow.file_hash(administration_path)}
        modes = ("direct", "administrations_only", "chart", "administrations")
    examples = train_examples() if "train_examples" in modes else []
    if examples:
        report["train_labels"] = Counter(label for _, label in examples)
    for mode in modes:
        rows = []
        for case in cases.values():
            predict = partial(clinical_choice, endpoint=endpoint, model=model, mode=mode, examples=examples,
                              administrations=administrations.get(case["case_key"], []))
            events, metrics = train.routed_visit(env, case, predict)
            rows.append(dict(case=case["case_key"], expected=train.order_reference(case), events=events, metrics=metrics))
        report["arms"][mode] = summarize(rows)
        output.with_name(f"{output.stem}-{mode}.private.json").write_text(json.dumps(rows, indent=2))
    with output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("eval",))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decoding", choices=("free",), required=True)
    parser.add_argument("--administration", type=Path)
    args = parser.parse_args()
    admin = args.administration or os.environ.get("DG_MED_ADMIN_CONTEXT")
    verify(args.data, args.endpoint, args.model, args.output, Path(admin) if admin else None)
