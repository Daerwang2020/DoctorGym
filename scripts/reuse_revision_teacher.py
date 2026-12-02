"""Rebuild a Train-only SFT supplement from already archived medication decisions."""
import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

import medication_multitask as medication
from prepare_revision_cohort import load, save
import multitask_posttrain as train


MODEL = "Qwen3.5-9B"


def digest(path):
    return train.workflow.file_hash(path)


def verify_files(root, files):
    for name, sha in files.items():
        if digest(root / name) != sha:
            raise ValueError("Frozen input hash changed")


def protected_patients(private, data, icustays, cohort):
    with closing(train.workflow.db(private / "patient-task-pool-v1.sqlite")) as db:
        held_out = {row[0] for row in db.execute(
            "SELECT DISTINCT patient FROM episodes WHERE patient IS NOT NULL "
            "AND partition IN ('legacy_eval','development','dev','test','eval')"
        )}
    held_out.update(patient for case, patient in train.workflow.icu_cohort(private, icustays)
                    if case["split"] in ("dev", "test"))
    held_out.update(row["patient"] for row in train.pq.read_table(data / "dev.parquet", columns=["patient"]).to_pylist())
    held_out.update(cohort["patients"][key] for key in cohort["teacher_keys"])
    return held_out


def verified_demos(packets, private, held_out, cohort):
    root = packets / "cohort"
    states = load(packets / "frozen-states.private.json")
    archived = load(packets / "trajectories.private.json")
    administrations = load(packets / "administrations.private.json")["cases"]["train"]
    ids = {row["case"] for row in archived}
    if len(ids) != len(archived) or ids != set(cohort["sft_keys"]):
        raise ValueError("Archived trajectories do not match the SFT roster")
    with (private / "decision-full-v1/screening.jsonl").open() as stream:
        index = {r["key"]: r for r in map(json.loads, stream) if r["key"] in ids}
    if set(index) != ids:
        raise ValueError("A case has no frozen source membership")
    people = [cohort["patients"][key] for key in ids]
    if len(set(people)) != len(people) or set(people) & held_out:
        raise ValueError("Archived Train cases overlap a protected or duplicate patient")

    result, origin = [], Counter()
    with tempfile.TemporaryDirectory(prefix="doctor-teacher-replay-") as scratch:
        env = train.replay.ReplayConsult(root / "train-cases.private.json", Path(scratch) / "ledger.sqlite",
                                         result_handoff=True, workflow_context=root / "train-chart.private.json")
        cases = {c["case_key"]: c for c in env.cases}
        for old in archived:
            key = old["case"]
            row, case = states[key], cases[key]
            origin[old["demo_source"]] += 1
            if (index[key]["partition"] != "train" or case["partition"] != "train" or
                    index[key]["patient"] != row["patient"] or row["patient"] != cohort["patients"][key] or
                    old["reference"] != row or row["task"] != medication.MEDICATION):
                raise ValueError("The archived input or patient partition does not match")
            if old["demo_source"] == "ledger_reference":
                continue
            expected = train.order_reference(case)
            if old["demo_source"] != "teacher_verified" or old["teacher_proposal"] != expected:
                raise ValueError("The archived teacher action lacks verified provenance")

            def replay_choice(obs, stage, prompt, schema):
                if stage != "medication":
                    return train.reference(case, stage)["diagnosis"]
                visible_prompt = medication.medication_prompt(obs, prompt, administrations[key])
                if (row["prompt"] != visible_prompt or row["allowed"] != list(schema["order"]) or
                        json.loads(row["reference"]) != {"order": expected}):
                    raise ValueError("Replay differs from the originally shown medication decision")
                return old["teacher_proposal"]

            events, facts = train.routed_visit(env, case, replay_choice)
            if (events != old["demo"] or not facts["strict_success"] or not facts["medication_decision_matches"] or
                    bool(facts["medication_written"]) != (expected != "maintain")):
                raise ValueError("The archived medication action did not reproduce the chart ledger")
            result.append(dict(row, messages=[{"role": "user", "content": row["prompt"]},
                                               {"role": "assistant", "content": row["reference"]}]))
    if not result:
        raise ValueError("No eligible model demonstrations")
    return result, origin


def build(source, private, icustays, output):
    if output.exists():
        raise FileExistsError("Use a new output directory for each data freeze")
    packets, data = source / "packets", source / "data"
    state = load(packets / "state-receipt.json")
    previous = load(data / "manifest.json")
    verify_files(packets, state["hashes"])
    verify_files(data, previous["sha256"])
    if state["dev_sha256"] != previous["sha256"]["dev.parquet"]:
        raise ValueError("The teacher selection and current corpus reference different Dev panels")
    selection = load(packets / "teacher-receipt.json")
    if selection != previous["teacher"] or selection["qualified"] != MODEL or selection["candidate_for_individual_checks"] != MODEL:
        raise ValueError("The archived teacher was not the qualified source")
    cohort = load(packets / "cohort.private.json")
    rows, origin = verified_demos(packets, private, protected_patients(private, data, icustays, cohort), cohort)
    if len(rows) != previous["verified_teacher_trajectories"]:
        raise ValueError("Verified sample count differs from archived manifest")
    existing = {
        (r["case"], r["stage"], r["prompt"], r["reference"])
        for r in train.pq.read_table(data / "sft.parquet", columns=["case", "stage", "prompt", "reference"]).to_pylist()
    }
    overlap = sum((r["case"], r["stage"], r["prompt"], r["reference"]) in existing for r in rows)
    teacher_strata = dict(Counter(row["stratum"] for row in rows))
    files = {}
    manifest = dict(
        protocol="doctor-archived-teacher-reuse-v1", model=MODEL, generated_new_model_calls=0,
        teacher_gate=selection["gate"], source_train_cases=sum(origin.values()),
        source_types=dict(origin), admitted_train_states=len(rows),
        admitted_train_patients=len({r["patient"] for r in rows}), admitted_by_order=teacher_strata,
        independently_replayed=len(rows), protected_patient_overlap=0,
        already_in_existing_sft=overlap, net_new_vs_existing_sft=len(rows)-overlap,
        supervised_scope="One verified historical medication action per case. Chart navigation, earlier diagnoses and signing were supplied by the original replay scaffold.",
        dev_sha256=state["dev_sha256"],
        inputs={name: digest(path) for name, path in {
            "archived_trajectories": packets / "trajectories.private.json",
            "teacher_gate": packets / "teacher-receipt.json",
            "state_receipt": packets / "state-receipt.json",
            "prior_sft_manifest": data / "manifest.json",
            "patient_pool": private / "patient-task-pool-v1.sqlite",
            "icu_episode_roster": private / "long-horizon-icu-v1/cases.json",
            "icu_patient_link": icustays,
        }.items()}, sha256=files,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="teacher-staging-", dir=output.parent))
    try:
        train.write_table(staging, "teacher-sft.parquet", rows, files)
        save(staging / "manifest.json", manifest)
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return manifest


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "private", "icustays", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.private, args.icustays, args.output), indent=2))
