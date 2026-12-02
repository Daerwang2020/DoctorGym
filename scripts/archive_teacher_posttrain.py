"""Assemble archived teacher SFT and train GRPO against verified medication transactions."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil

import medication_multitask as medication
import multitask_posttrain as train
from prepare_revision_cohort import load, save
from reuse_revision_teacher import digest, verify_files


MEDICATION = medication.MEDICATION
RL_STEPS = 18
DEV_FILES = ("dev.parquet", "dev-cases.private.json", "dev-chart.private.json", "administrations.private.json")


def identity(row):
    return row["task"], row["case"], row["stage"], row["prompt"], row["reference"]


def select_rollouts(med_rows, other, teacher_ids):
    groups = {}
    for action in train.replay.OPERATIONS:
        choices = [row for row in med_rows.values() if row["stratum"] == action]
        # Revisit states with few accepted teacher demonstrations first.
        choices.sort(key=lambda r: (r["case"] in teacher_ids, train.workflow.digest("archive-rl|" + r["case"])))
        if len(choices) < 12:
            raise ValueError("A medication action has fewer than 12 distinct training states")
        groups[action] = choices[:12]
    meds = iter(train.interleave(groups))
    anchors = {
        task: sorted((row for row in rows if task in train.OLD_TASKS or row["case"] in med_rows),
                     key=lambda r: train.workflow.digest("archive-rl|" + repr(identity(r))))[:8]
        for task, rows in other.items()
    }
    if any(len(rows) < 8 for rows in anchors.values()):
        raise ValueError("Insufficient retention states with matching replay context")
    retention = iter(train.interleave(anchors))
    return [row for _ in range(RL_STEPS) for row in (next(meds), next(retention), next(meds), next(retention))]


def prepare(source, teacher, screening, output):
    original = load(source / "manifest.json")
    archived = load(teacher / "manifest.json")
    verify_files(source, original["sha256"])
    verify_files(teacher, archived["sha256"])
    if archived["dev_sha256"] != original["sha256"]["dev.parquet"] or archived["protected_patient_overlap"]:
        raise ValueError("The archive and prior SFT use different patient or Dev contracts")

    authors = train.pq.read_table(teacher / "teacher-sft.parquet").to_pylist()
    teacher_ids = {r["case"] for r in authors}
    if len(teacher_ids) != len(authors) or len(authors) != archived["admitted_train_states"]:
        raise ValueError("Archived teacher samples differ from the verified patient roster")

    os.environ["DG_DATA"] = str(source.resolve())
    with screening.open() as stream:
        patients = {r["key"]: r for r in map(json.loads, stream)}
    admin = load(source / "train-administrations.private.json")
    reference = medication.make_medication_rows("train", admin, patients)
    if not teacher_ids <= set(reference):
        raise ValueError("A teacher sample is outside the expected Train data")
    for row in authors:
        if identity(row) != identity(reference[row["case"]]) or row["patient"] != reference[row["case"]]["patient"]:
            raise ValueError("Archived teacher sample differs from the regenerated evidence")

    old = train.pq.read_table(source / "sft.parquet").to_pylist()
    other = {task: [r for r in old if r["task"] == task] for task in train.TASKS if task != MEDICATION}
    if any(not rows for rows in other.values()):
        raise ValueError("Six-task SFT requires all five retention tasks")
    med = {row["case"]: row for row in authors}
    med.update({key: row for key, row in reference.items() if key not in med})
    sft = train.interleave({**other, MEDICATION: list(med.values())})
    dev = train.pq.read_table(source / "dev.parquet").to_pylist()
    if {r["patient"] for r in sft} & {r["patient"] for r in dev}:
        raise ValueError("Train patients overlap Dev")
    grpo = select_rollouts(med, other, teacher_ids)
    admins = load(source / "administrations.private.json")["cases"]["dev"]
    if set(admins) != {r["case"] for r in dev if r["task"] == MEDICATION}:
        raise ValueError("Dev administrations differ from the frozen assessment roster")

    output.mkdir(mode=0o700, exist_ok=False)
    files = {}
    for name in (*DEV_FILES, "train-cases.private.json", "train-chart.private.json", "train-administrations.private.json"):
        shutil.copyfile(source / name, output / name)
        files[name] = digest(output / name)
    supervised = [dict(r, messages=[{"role": "user", "content": r["prompt"]},
                                    {"role": "assistant", "content": r["reference"]}]) for r in sft]
    train.write_table(output, "sft.parquet", supervised, files)
    train.write_table(output, "grpo.parquet", [medication.pack(r, "train") for r in grpo], files)
    train.write_table(output, "grpo-dev.parquet", [medication.pack(r, "dev") for r in dev], files)
    manifest = dict(
        version="doctorgym-archived-teacher-posttrain-v1", sha256=files,
        source_dev_sha256=original["source_dev_sha256"], rows=dict(sft=len(sft), grpo=len(grpo), dev=len(dev)),
        source_teacher_manifest=digest(teacher / "manifest.json"), source_sft_manifest=digest(source / "manifest.json"),
        verified_teacher=dict(model=archived["model"], n=len(teacher_ids), by_action=archived["admitted_by_order"]),
        historical_action_reference=len(med) - len(teacher_ids), patient_overlap=0,
        tasks={split: dict(Counter(r["task"] for r in rows)) for split, rows in (("sft", sft), ("grpo", grpo), ("dev", dev))},
        grpo_medication_by_action=dict(Counter(r["stratum"] for r in grpo if r["task"] == MEDICATION)),
        grpo_unique_medication=len({r["case"] for r in grpo if r["task"] == MEDICATION}),
        historical_action_reward="1 for closed and verified matching decision, -1 for a real write on recorded maintenance, otherwise 0",
    )
    save(output / "manifest.json", manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}), flush=True)


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    row = json.loads(ground_truth)
    if row["task"] != MEDICATION:
        return medication.compute_score(data_source, solution_str, ground_truth, extra_info)
    if row["split"] not in ("train", "dev") or data_source != f"{medication.VERSION}/{MEDICATION}":
        raise ValueError("Invalid medication reward source")
    parsed = train.replay.parse_reply(solution_str)
    choice = parsed.get("order") if parsed and set(parsed) == {"order"} else None
    if not isinstance(choice, str) or choice not in train.replay.OPERATIONS:
        return {"score": 0.0, "valid_format": 0.0, "false_medication_change": 0.0}
    env, cases, _owner = train.reward_environment(row["split"])
    case = cases[row["case"]]
    expected = train.order_reference(case)
    if json.loads(row["reference"]) != {"order": expected}:
        raise ValueError("Reward reference does not match the case ledger")

    def decision(obs, stage, prompt, schema):
        return choice if stage == "medication" else train.reference(case, stage)["diagnosis"]

    _, readback = train.routed_visit(env, case, decision)
    correct = readback["strict_success"] and readback["medication_decision_matches"]
    false_change = expected == "maintain" and readback["medication_written"]
    return dict(score=float(correct)-float(false_change), valid_format=float(not solution_str.lstrip().startswith("```")),
                false_medication_change=float(false_change))


def preflight(data, model):
    medication.preflight(data, model)
    for name in ("grpo.parquet", "grpo-dev.parquet"):
        tested = 0
        for row in train.pq.read_table(data / name).to_pylist():
            target = row["reward_model"]["ground_truth"]
            truth = json.loads(target)
            if truth["task"] != MEDICATION:
                continue
            def reward(choice):
                return compute_score(row["data_source"], choice, target)["score"]
            if reward(truth["reference"]) != 1 or reward("{}") != 0:
                raise ValueError("Closed-loop medication reward failed positive or invalid control")
            if json.loads(truth["reference"])["order"] == "maintain" and reward('{"order":"add_potassium_chloride"}') != -1:
                raise ValueError("A false medication write did not receive its penalty")
            tested += 1
        print(f"{name}: {tested} medication states independently verified to the signed ledger", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("prepare")
    for name in ("source", "teacher", "screening", "output"):
        build.add_argument("--" + name, type=Path, required=True)
    audit = sub.add_parser("preflight")
    for name in ("data", "model"):
        audit.add_argument("--" + name, type=Path, required=True)
    args = vars(parser.parse_args())
    {"prepare": prepare, "preflight": preflight}[args.pop("command")](**args)
