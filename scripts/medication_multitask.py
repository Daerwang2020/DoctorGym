"""Train a 4B multidisciplinary model with time-filtered medication evidence."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import io
import json
import os
from pathlib import Path
import shutil

import consult_replay_reward as replay
import eval_routed_consult as routed
import multitask_posttrain as train

VERSION = "doctorgym-medication-multitask-v1"
MEDICATION = "consult_medication"
SFT_PER_OPERATION = 24
GRPO_PER_OPERATION = 10
GRPO_STEPS = 15


def medication_prompt(obs, prompt, administrations):
    evidence = routed.medication_chart(obs)
    evidence["recorded_administrations"] = administrations
    return (
        prompt + "\n\nAvailable medication evidence at the report time. "
        "The trend is repeat minus baseline. Earlier orders and charted administrations are separate records. "
        "An empty administration list means this source supplied no qualifying entry. "
        "Use the current chart to decide whether to maintain, add, or revise.\n"
        + train.workflow.json_text(evidence)
    )


def assert_files(root, manifest):
    for name, digest in manifest["sha256"].items():
        if train.workflow.file_hash(root / name) != digest:
            raise ValueError(f"Frozen input changed: {name}")


def make_medication_rows(split, administration, patient_index):
    env, cases, _owner = train.reward_environment(split)
    if set(cases) != set(administration):
        raise ValueError("Medication history and case roster differ")
    partition = "train" if split == "train" else "development"
    rows = {}
    for key, case in cases.items():
        patient = patient_index[key]
        if patient["partition"] != partition or case["partition"] != partition:
            raise ValueError("A medication case is outside its original patient split")
        obs = next(obs for stage, _, obs in train.grades(env, case) if stage == "medication")
        _, _, base_prompt = train.consult_prompt(obs, "medication", checked=True)
        label = train.order_reference(case)
        rows[key] = dict(task=MEDICATION, case=key, patient=patient["patient"], stage="medication",
                         prompt=medication_prompt(obs, base_prompt, administration[key]),
                         reference=train.workflow.json_text({"order": label}), stratum=label, image_path=None)
    return rows


def balanced_medication(rows, limit, salt):
    pools = {}
    for label in replay.OPERATIONS:
        pool = [row for row in rows.values() if row["stratum"] == label]
        pools[label] = sorted(pool, key=lambda r: train.workflow.digest(f"{salt}|{r['case']}"))
    if any(not pool for pool in pools.values()):
        raise ValueError("A medication operation has no training cases")
    return [pools[label][i % len(pools[label])] for i in range(limit) for label in replay.OPERATIONS]


def pack(row, split):
    images = []
    if row["image_path"]:
        with io.BytesIO() as png:
            train.workflow.load_image(row["image_path"]).save(png, format="PNG")
            images.append({"bytes": png.getvalue()})
    target = {key: row[key] for key in ("task", "case", "stage", "reference")}
    target["split"] = split
    return dict(data_source=f"{VERSION}/{row['task']}",
                prompt=[dict(role="user", content=("<image>\n" if images else "") + row["prompt"])],
                images=images, reward_model=dict(ground_truth=train.workflow.json_text(target), style="rule"))


def prepare(source, administration, screening, output):
    original = json.loads((source / "manifest.json").read_text())
    assert_files(source, original)
    evidence = json.loads(administration.read_text())
    if evidence["dev_sha256"] != original["sha256"]["dev.parquet"]:
        raise ValueError("Administration evidence belongs to another Dev panel")
    with screening.open() as stream:
        patients = {row["key"]: row for row in map(json.loads, stream)}

    os.environ["DG_DATA"] = str(source.resolve())
    med_train = make_medication_rows("train", evidence["cases"]["train"], patients)
    med_dev = make_medication_rows("dev", evidence["cases"]["dev"], patients)
    previous_train = train.pq.read_table(source / "sft.parquet").to_pylist()
    previous_dev = train.pq.read_table(source / "dev.parquet").to_pylist()
    selected_dev = {r["case"]: r for r in previous_dev if r["task"] == MEDICATION}
    for key, row in med_dev.items():
        old = selected_dev[key]
        if any(row[f] != old[f] for f in ("reference", "patient", "case", "stratum")):
            raise ValueError("The Dev medication roster, labels or patient split changed")
    if set(selected_dev) != set(med_dev):
        raise ValueError("The original Dev medication panel changed")
    groups = {
        task: [r for r in previous_train if r["task"] == task]
        for task in train.TASKS if task != MEDICATION
    }
    sft_med = balanced_medication(med_train, SFT_PER_OPERATION, "sft")
    train_rows = train.interleave({**groups, MEDICATION: sft_med})
    dev_rows = [med_dev[row["case"]] if row["task"] == MEDICATION else row for row in previous_dev]
    train_patients = {row["patient"] for row in train_rows}
    dev_patients = {row["patient"] for row in dev_rows}
    if train_patients & dev_patients:
        raise ValueError("A training patient is in Dev")

    rl_med = iter(balanced_medication(med_train, GRPO_PER_OPERATION, "grpo"))
    rl_other = iter(train.interleave({
        task: sorted(rows, key=lambda r: train.workflow.digest(f"grpo|{task}|{r['case']}"))[:6]
        for task, rows in groups.items()
    }))
    grpo_rows = [row for _ in range(GRPO_STEPS)
                 for row in (next(rl_med), next(rl_other), next(rl_med), next(rl_other))]
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    hashes = {}
    for split in ("train", "dev"):
        for kind in ("cases", "chart"):
            name = f"{split}-{kind}.private.json"
            shutil.copyfile(source / name, output / name)
            hashes[name] = train.workflow.file_hash(output / name)
    name = "administrations.private.json"
    shutil.copyfile(administration, output / name)
    hashes[name] = train.workflow.file_hash(output / name)

    for name, rows in (("sft.parquet", train_rows), ("dev.parquet", dev_rows)):
        packed = [dict(row, messages=[{"role": "user", "content": row["prompt"]},
                                     {"role": "assistant", "content": row["reference"]}]) for row in rows]
        train.write_table(output, name, packed, hashes)
    for name, rows, split in (("grpo.parquet", grpo_rows, "train"), ("grpo-dev.parquet", dev_rows, "dev")):
        train.write_table(output, name, [pack(r, split) for r in rows], hashes)

    def counts(rows):
        med = [r for r in rows if r["task"] == MEDICATION]
        return dict(tasks=Counter(r["task"] for r in rows), order_rows=Counter(r["stratum"] for r in med),
                    distinct_order_cases={label: len({r["case"] for r in med if r["stratum"] == label})
                                          for label in replay.OPERATIONS})
    manifest = dict(version=VERSION, sha256=hashes, source_dev_sha256=original["sha256"]["dev.parquet"],
                    patient_overlap=0, patients=dict(train=len(train_patients), dev=len(dev_patients)),
                    rows=dict(sft=len(train_rows), grpo=len(grpo_rows), dev=len(dev_rows)),
                    balance=dict(sft=counts(train_rows), grpo=counts(grpo_rows), dev=counts(dev_rows)),
                    administration_coverage=evidence["coverage"])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: manifest[key] for key in ("rows", "patients", "balance")}), flush=True)


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    row = json.loads(ground_truth)
    if row["task"] not in train.TASKS or row["split"] not in ("train", "dev") or data_source != f"{VERSION}/{row['task']}":
        raise ValueError("Unexpected medication-multitask reward source")
    result = train.assess(solution_str, row, row["split"])
    false_change = (row["task"] == MEDICATION and json.loads(row["reference"])["order"] == "maintain"
                    and result["medication_written"])
    return dict(score=1.0 if result["correct"] else -1.0 if false_change else 0.0,
                valid_format=float(result["format"]), false_medication_change=float(false_change))


def preflight(data, model=None):
    os.environ["DG_DATA"] = str(data.resolve())
    manifest = json.loads((data / "manifest.json").read_text())
    assert_files(data, manifest)
    for name in ("grpo.parquet", "grpo-dev.parquet"):
        rows = train.pq.read_table(data / name).to_pylist()
        mistakes = 0
        for row in rows:
            ground = row["reward_model"]["ground_truth"]
            expected = json.loads(ground)["reference"]
            if compute_score(row["data_source"], expected, ground)["score"] != 1:
                raise ValueError("The reference did not verify against the environment")
            if compute_score(row["data_source"], "{}", ground)["score"] != 0:
                raise ValueError("An empty answer received reward")
            if json.loads(expected).get("order") == "maintain":
                wrong = train.workflow.json_text({"order": "add_potassium_chloride"})
                if compute_score(row["data_source"], wrong, ground)["score"] != -1:
                    raise ValueError("A recorded false change was not penalized")
                mistakes += 1
        print(f"{name}: {len(rows)} reference and invalid pairs, {mistakes} false writes checked", flush=True)
    if model:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        prompts = [
            row["messages"][0:1] for name in ("sft.parquet", "dev.parquet")
            for row in train.pq.read_table(data / name).to_pylist() if row["task"] == MEDICATION
        ]
        longest = max(len(tokenizer.apply_chat_template(p, add_generation_prompt=True,
                                                       enable_thinking=False, tokenize=True, return_dict=False))
                      for p in prompts)
        if longest > 3072:
            raise ValueError(f"Medication context exceeds the registered token budget: {longest}")
        print(f"Longest medication prompt: {longest} tokens", flush=True)


def evaluate(data, endpoint, model, output, decoding):
    os.environ["DG_DATA"] = str(data.resolve())
    manifest = json.loads((data / "manifest.json").read_text())
    assert_files(data, manifest)
    rows = train.pq.read_table(data / "dev.parquet").to_pylist()
    predict = partial(train.predict, endpoint=endpoint, model=model, constrained=decoding == "constrained")
    with ThreadPoolExecutor(max_workers=4) as executor:
        fixed = list(executor.map(predict, rows))
    output.with_suffix(".private.json").write_text(json.dumps(fixed))
    summary = dict(model=model, decoding=decoding, dev_sha256=manifest["sha256"]["dev.parquet"],
                   source_dev_sha256=manifest["source_dev_sha256"], **train.summarize(fixed))
    if decoding == "free":
        administration = json.loads((data / "administrations.private.json").read_text())["cases"]["dev"]
        env, cases, _owner = train.reward_environment("dev")

        def visit(entry):
            key, case = entry
            def choose(obs, stage, prompt, schema):
                if stage == "medication":
                    prompt = medication_prompt(obs, prompt, administration[key])
                return train.model_choice(endpoint, model, prompt, schema)
            events, metrics = train.routed_visit(env, case, choose)
            return dict(case=key, expected=train.order_reference(case), events=events, metrics=metrics)
        with ThreadPoolExecutor(max_workers=4) as executor:
            episodes = list(executor.map(visit, cases.items()))
        output.with_name("closed-loop.private.json").write_text(json.dumps(episodes))
        summary["closed_loop"] = dict(protocol=train.ROUTED_PROTOCOL, **routed.summarize(episodes))
    with output.open("x") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary), flush=True)


def compare(root, output):
    data = root / "data"
    manifest = json.loads((data / "manifest.json").read_text())
    assert_files(data, manifest)
    stages = ("base-dev", "warm-dev", "sft-dev", "grpo-dev")
    reports, details, episodes = {}, {}, {}
    for stage in stages:
        reports[stage], details[stage] = {}, {}
        for decoding, name in (("free", "workflow.json"), ("constrained", "workflow-constrained.json")):
            file = root / stage / name
            report = json.loads(file.read_text())
            rows = json.loads(file.with_suffix(".private.json").read_text())
            if (report["dev_sha256"] != manifest["sha256"]["dev.parquet"]
                    or report["decoding"] != decoding or len(rows) != manifest["rows"]["dev"]):
                raise ValueError("The fixed evidence panel differs across checkpoints")
            reports[stage][decoding] = report
            details[stage][decoding] = rows
        episodes[stage] = json.loads((root / stage / "closed-loop.private.json").read_text())
        if reports[stage]["free"]["closed_loop"]["protocol"] != train.ROUTED_PROTOCOL:
            raise ValueError("Closed-loop protocol changed")
    comparisons = {}
    for a, b in (("base-dev", "warm-dev"), ("warm-dev", "sft-dev"), ("sft-dev", "grpo-dev"),
                 ("warm-dev", "grpo-dev")):
        pair = {}
        for mode in ("free", "constrained"):
            before, after = details[a][mode], details[b][mode]
            identity = lambda r: (r["task"], r["case"], r["stratum"], r["stage"])
            if list(map(identity, before)) != list(map(identity, after)):
                raise ValueError("The paired decisions are different")
            pair[mode] = {
                task: {field: train.paired_counts([r for r in before if r["task"] == task],
                                                [r for r in after if r["task"] == task], field)
                       for field in ("correct", "format")}
                for task in train.TASKS
            }
        comparisons[f"{a}/{b}"] = pair

    roster = [r["case"] for r in episodes["warm-dev"]]
    if len(roster) != 8 or any([r["case"] for r in rows] != roster for rows in episodes.values()):
        raise ValueError("The same eight visits are required across models")
    coverage = json.loads((data / "administrations.private.json").read_text())["cases"]["dev"]
    anonymous = []
    for i, key in enumerate(roster):
        entry = dict(case_number=i+1, administration_available=bool(coverage[key]),
                     historical_order=episodes["warm-dev"][i]["expected"], checkpoints={})
        for stage in stages:
            row = episodes[stage][i]
            actions = [a["proposed"] for a in row["events"] if a["stage"] == "medication" and not a["error"]]
            if len(actions) > 1 or (actions and actions[0] not in replay.OPERATIONS):
                raise ValueError("Visit contains an invalid medication decision")
            metric = row["metrics"]
            entry["checkpoints"][stage] = dict(
                submitted=actions[0] if actions else None, ledger_changed=metric["medication_written"],
                matches_history=metric["medication_decision_matches"], strict=metric["strict_success"])
        anonymous.append(entry)
    contracts = {stage: json.loads((root / stage / "run-contract.json").read_text())
                 for stage in ("sft", "grpo")}
    if any(contract["data"] != manifest["sha256"] for contract in contracts.values()):
        raise ValueError("Training used different data")
    with output.open("x") as stream:
        json.dump(dict(manifest=manifest, training=contracts, checkpoints=reports, paired=comparisons,
                       anonymous_visits=anonymous), stream, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    for name in ("source", "administration", "screening", "output"):
        build.add_argument(f"--{name}", type=Path, required=True)
    audit = commands.add_parser("preflight")
    audit.add_argument("--data", type=Path, required=True)
    audit.add_argument("--model", type=Path)
    ev = commands.add_parser("eval")
    ev.add_argument("--data", type=Path, required=True)
    ev.add_argument("--endpoint", required=True)
    ev.add_argument("--model", required=True)
    ev.add_argument("--output", required=True, type=Path)
    ev.add_argument("--decoding", choices=("free", "constrained"), required=True)
    pair = commands.add_parser("compare")
    pair.add_argument("--root", type=Path, required=True)
    pair.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    {"prepare": prepare, "preflight": preflight, "eval": evaluate, "compare": compare}[args.pop("command")](**args)


if __name__ == "__main__":
    main()
