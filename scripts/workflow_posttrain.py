"""Patient-disjoint development mix and paired workflow evaluation on the data host."""

import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import time
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

TASKS = {
    "icu_reassessment": {
        "syndromes": ["stable", "sepsis", "circulatory_shock", "respiratory_failure",
                      "acute_kidney_injury", "coagulopathy_hepatic"],
        "escalation": ["vasopressor_escalation", "respiratory_ventilation_support",
                       "fluid_or_abx_resuscitation", "renal_support", "increase_monitoring", "continue_routine"],
    },
    "evidence_acquisition": {"action": ["monitor", "fluid_respiratory", "nursing_exam", "plans", "skip"]},
    "order_reassessment": {
        "diagnosis": ["low", "normal", "high", "uncertain"],
        "order": ["maintain", "add_potassium_chloride", "revise_potassium_chloride"],
    },
    "chest_image": {"finding": ["present", "absent"]},
}
FINDINGS = ("Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion")
LIMITS = {"sft": 40, "dev": 16}
SEED = "doctor-workflow-v1"
MULTI_VALUE = {"syndromes"}


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def json_text(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=False)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def db(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def example(task, patient, case, instruction, evidence, reference, stratum, image_path=None):
    schema = TASKS[task]
    fields = "; ".join(
        f"{field}: {'array of unique ' if field in MULTI_VALUE else ''}values from {', '.join(choices)}"
        for field, choices in schema.items()
    )
    prompt = f"{instruction}\n\nVisible evidence\n{evidence}\n\nReturn one JSON object with exactly these fields. {fields}."
    return dict(task=task, patient=patient, case=case, prompt=prompt, reference=json_text(reference),
                stratum=stratum, image_path=image_path)


def icu_cohort(source, icustays):
    cases = json.loads((source / "long-horizon-icu-v1/cases.json").read_text())
    roster = {c["case_id"] for c in cases}
    patients = {}
    with icustays.open() as stream:
        for row in csv.DictReader(stream):
            case_id = "lh_icu_" + digest(str(int(row["stay_id"])))[:12]
            if case_id in roster:
                patients[case_id] = digest(f"mimic|{int(row['subject_id'])}")
    if patients.keys() != roster:
        raise ValueError("ICU patient linkage is incomplete")
    return [(case, patients[case["case_id"]]) for case in cases]


def icu_candidates(cohort, pool):
    for case, patient in cohort:
        case_id = case["case_id"]
        split = {"train": "sft", "dev": "dev"}.get(case["split"])
        if split is None:
            continue
        if split == "sft" and pool.get(patient) == "development":
            continue
        # Use the same predeclared cutoff for every case. Historical labels can
        # reflect the next few hours, so this is a prediction task.
        turn = case["rounds"][2]
        target = {k: turn["ground_truth"][k] for k in TASKS["icu_reassessment"]}
        visible = json_text({"hour": turn["icu_hour"], "unit": case["careunit"], **turn["channels"]})
        yield split, example(
            "icu_reassessment", patient, case_id,
            "From the available ICU measurements, forecast the benchmark's current or imminent syndromes "
            "and its next escalation category. Use stable only when no listed syndrome is supported.",
            visible, target, target["escalation"],
        )


def evidence_candidates(source, pool):
    # Keep the exact source tables used by RecheckEnv without importing its Gym
    # runtime into the preprocessing job.
    channels = {
        "monitor": ("vitalperiodic", "vitalaperiodic"),
        "fluid_respiratory": ("intakeoutput", "respiratorycharting"),
        "nursing_exam": ("nursecharting", "nurseassessment", "physicalexam"),
        "plans": ("diagnosis", "treatment", "careplangoal", "note"),
    }
    categories = {kind: channel for channel, kinds in channels.items() for kind in kinds}
    menu = json_text(channels)
    with (source / "eicu-full-k-v1.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda r: digest(f"{SEED}|eicu|{r['stay']}|{r['index_offset']}"))
    covered = set()
    with db(source / "eicu-modalities.sqlite") as conn:
        for row in rows:
            patient = digest(f"eicu|{row['patient']}")
            split = {"train": "sft", "development": "dev"}.get(pool.get(patient))
            if split is None or patient in covered:
                continue
            # Bound preprocessing, stratify independent of model outcomes.
            key = digest(f"{SEED}|{row['stay']}|request")
            cut = int(row["index_offset"])
            hour = int(key[:8], 16) % 6
            start = cut - 360 + 60 * hour
            available = {
                item[0] for item in conn.execute(
                    "SELECT DISTINCT modality FROM evidence WHERE stay=? AND available>? "
                    "AND available<=? AND observed>?",
                    (int(row["stay"]), start, start + 60, cut - 360),
                ) if item[0] in categories
            }
            if not available:
                continue
            present = sorted(available)
            absent = sorted(categories.keys() - available)
            request_pool = present if int(key[8:10], 16) % 2 else absent
            if not request_pool:
                continue
            requested = request_pool[int(key[10:18], 16) % len(request_pool)]
            action = categories[requested] if requested in available else "skip"
            visible = json_text({"unit": row["unit"], "requested_source": requested,
                                 "sources_in_closed_hour_index": present, "channel_to_sources": channels})
            covered.add(patient)
            yield split, example(
                "evidence_acquisition", patient, f"eicu-{row['stay']}-{start}",
                "Choose one evidence action from the closed replay hour. Query the channel that will return "
                "the requested source if it is indexed. Skip when no matching record was released in this hour. "
                "Channel catalog: " + menu, visible, {"action": action},
                f"{categories[requested]}:{'read' if action != 'skip' else 'skip'}",
            )


def order_candidates(source, dataset, pool):
    with (source / "decision-full-v1/screening.jsonl").open() as stream:
        records = {r["key"]: r for r in map(json.loads, stream)}
    for split, partition in (("sft", "train"), ("dev", "development")):
        for row in pq.read_table(dataset / f"{split}.parquet").to_pylist():
            case = row["extra_info"]["case"]
            record = records[case]
            patient = record["patient"]
            if record["partition"] != partition or pool.get(patient) != partition:
                raise ValueError("Order example conflicts with the frozen patient assignment")
            if split == "sft":
                prompt, answer = row["messages"]
                prompt = prompt["content"]
                answer = json.loads(answer["content"])
                target = dict(diagnosis=answer["diagnosis"], order=next(iter(answer["orders"]), "maintain"))
            else:
                prompt = row["prompt"][0]["content"]
                answer = json.loads(row["reward_model"]["ground_truth"])
                target = dict(diagnosis=answer["status"], order=next(iter(answer["expected_actions"]), "maintain"))
            evidence = prompt.split("\n\nReturn one raw JSON object", 1)[0].split("\n", 1)[1]
            yield split, example(
                "order_reassessment", patient, case,
                "Classify the released potassium as low below 3.5 mEq/L, high above 5.0, normal otherwise, "
                "or uncertain if unavailable. Forecast the next recorded potassium chloride order delta "
                "within four hours or until the next result. Use maintain if no order change is expected. "
                "Use revise for a change or discontinuation of an earlier order.",
                evidence, target, target["order"],
            )


def chest_candidates(source, pool):
    buckets = defaultdict(list)
    with db(source / "chest-modalities.sqlite") as conn:
        query = "SELECT path, target FROM images WHERE source='chexpert' AND split='train'"
        for path, target in conn.execute(query):
            patient = digest("chexpert|" + re.search(r"/(patient\d+)/", path).group(1))
            # A development fold within the official train split keeps official
            # validation patients outside both post-training and this comparison.
            if pool.get(patient) == "legacy_eval":
                continue
            marker = digest(f"{SEED}|{patient}")
            split = "dev" if int(marker[:8], 16) % 10 == 0 else "sft"
            if int(marker[8:16], 16) % 17 != 0:
                continue
            target = json.loads(target)
            for finding in FINDINGS:
                label = {"0": "absent", "0.0": "absent", "1": "present", "1.0": "present"}.get(str(target[finding]))
                if label is not None:
                    buckets[split, finding, label].append((path, patient))
    for (split, finding, label), rows in sorted(buckets.items()):
        for path, patient in sorted(rows, key=lambda r: digest(f"{SEED}|{r[0]}|{finding}"))[:90]:
            if "frontal" not in Path(path).name.lower() or not Path(path).is_file():
                continue
            yield split, example(
                "chest_image", patient, digest(path),
                "Inspect the supplied frontal chest radiograph. Classify the indicated finding as present or absent.",
                json_text({"finding_to_assess": finding}), {"finding": label}, f"{finding}:{label}", path,
            )


def balance(rows, limit, used_patients):
    buckets = defaultdict(list)
    for row in sorted(rows, key=lambda r: digest(f"{SEED}|{r['case']}|{r['stratum']}")):
        buckets[row["stratum"]].append(row)
    chosen = []
    while buckets and len(chosen) < limit:
        for name in sorted(buckets, key=lambda s: digest(f"{SEED}|{s}")):
            members = buckets[name]
            while members and members[-1]["patient"] in used_patients:
                members.pop()
            if not members:
                del buckets[name]
                continue
            row = members.pop()
            used_patients.add(row["patient"])
            chosen.append(row)
            if len(chosen) == limit:
                break
    return chosen


def freeze(source, icustays, previous, output):
    with db(source / "patient-task-pool-v1.sqlite") as conn:
        pool = dict(conn.execute("SELECT DISTINCT patient, partition FROM episodes WHERE patient IS NOT NULL"))
    cohort = icu_cohort(source, icustays)
    sealed = {patient for patient, partition in pool.items() if partition == "legacy_eval"}
    sealed.update(patient for case, patient in cohort if case["split"] == "test")
    icu_dev = {patient for case, patient in cohort if case["split"] == "dev"}
    candidates = defaultdict(list)
    exclusions = Counter()
    for loader in (order_candidates(source, previous, pool), icu_candidates(cohort, pool),
                   evidence_candidates(source, pool), chest_candidates(source, pool)):
        for split, row in loader:
            patient = row["patient"]
            if patient in sealed or (split == "sft" and patient in icu_dev):
                exclusions[split, row["task"]] += 1
                continue
            candidates[split, row["task"]].append(row)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError("The development mix is already frozen")
    used = set()
    counts, strata, files = {}, {}, {}
    # Give development and scarce recorded-order cases priority on an overlap.
    for split in ("dev", "sft"):
        rows = []
        by_task = {}
        for task in ("order_reassessment", "icu_reassessment", "evidence_acquisition", "chest_image"):
            kept = balance(candidates[split, task], LIMITS[split], used)
            if len(kept) < 6:
                raise ValueError(f"Insufficient {split} examples for {task}: {len(kept)}")
            rows.extend(kept)
            by_task[task] = dict(Counter(r["stratum"] for r in kept))
        rows.sort(key=lambda r: digest(f"{SEED}|{r['task']}|{r['case']}"))
        for row in rows:
            row["messages"] = [{"role": "user", "content": row["prompt"]},
                               {"role": "assistant", "content": row["reference"]}]
        name = f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), output / name)
        files[name] = file_hash(output / name)
        counts[split] = len(rows)
        strata[split] = by_task
    if used & sealed:
        raise ValueError("A selected patient overlaps a sealed panel")
    manifest = dict(version=SEED, rows=counts, strata=strata, sha256=files, patient_overlap=0,
                    sealed_patient_overlap=0, excluded_patient_candidates={"/".join(k): v for k, v in exclusions.items()},
                    source_roster_sha256=file_hash(source / "evaluation-v1.jsonl"),
                    source_pool_file_sha256=file_hash(source / "patient-task-pool-v1.sqlite"))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"rows": counts, "patient_overlap": 0, "strata": strata}), flush=True)


def load_image(path):
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        return ImageOps.pad(image.convert("RGB"), (448, 448), color="black")


def content_for(row, mask_image=False):
    content = row["prompt"]
    if row["image_path"] and not mask_image:
        buffer = io.BytesIO()
        load_image(row["image_path"]).save(buffer, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        return [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": content}]
    return content


def assess(answer, row):
    task = TASKS[row["task"]]
    reference = json.loads(row["reference"])
    try:
        if not isinstance(answer, str):
            raise ValueError("Missing answer")
        exact_object = not answer.lstrip().startswith("```")
        obj = json.loads(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", answer, flags=re.IGNORECASE))
        if not isinstance(obj, dict):
            raise ValueError("Expected an object")
    except ValueError:
        return dict(format=False, correct=False, fields={key: False for key in task})
    normalized = {}
    for field, allowed in task.items():
        value = obj.get(field)
        if field in MULTI_VALUE:
            if (isinstance(value, list) and value and all(isinstance(v, str) and v in allowed for v in value)
                    and len(set(value)) == len(value) and ("stable" not in value or len(value) == 1)):
                normalized[field] = sorted(value)
                reference[field] = sorted(reference[field])
        elif isinstance(value, str) and value in allowed:
            normalized[field] = value
    matched = {key: normalized.get(key) == value for key, value in reference.items()}
    return dict(format=exact_object and obj.keys() == task.keys() and normalized.keys() == task.keys(),
                correct=all(matched.values()), fields=matched)


def request_result(row, endpoint, model, mask_image=False, temperature=0, seed=None, constrained=False):
    payload = dict(model=model, temperature=temperature, max_tokens=160,
                   chat_template_kwargs={"enable_thinking": False},
                   messages=[{"role": "user", "content": content_for(row, mask_image)}])
    if seed is not None:
        payload["seed"] = seed
    if constrained:
        props = {}
        for field, choices in TASKS[row["task"]].items():
            enum = {"type": "string", "enum": choices}
            props[field] = {"type": "array", "items": enum, "minItems": 1, "maxItems": len(choices)} \
                if field in MULTI_VALUE else enum
        payload["structured_outputs"] = {
            "json": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
        }
    request = urllib.request.Request(endpoint, json_text(payload).encode(), {"Content-Type": "application/json"})
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=180) as response:
        reply = json.load(response)
    choice = reply["choices"][0]
    return dict(task=row["task"], stratum=row["stratum"], case=row["case"], patient=row["patient"],
                evidence_sha256=digest(row["prompt"]), mode="masked" if mask_image else "original",
                new_tokens=reply["usage"]["completion_tokens"], outcome=choice["finish_reason"],
                seconds=round(time.monotonic() - started, 3), **assess(choice["message"]["content"], row))


def evaluate(data, endpoint, model, output, decoding):
    manifest = json.loads((data / "manifest.json").read_text())
    path = data / "dev.parquet"
    if file_hash(path) != manifest["sha256"][path.name]:
        raise ValueError("Frozen development file changed")
    rows = pq.read_table(path).to_pylist()
    chest = [row for row in rows if row["image_path"]]
    predict = partial(request_result, endpoint=endpoint, model=model, constrained=decoding == "constrained")
    with ThreadPoolExecutor(max_workers=4) as executor:
        result = list(executor.map(predict, rows))
        result.extend(executor.map(partial(predict, mask_image=True), chest))
    if len(result) != manifest["rows"]["dev"] + len(chest):
        raise ValueError("Development population changed")
    with output.open("x") as stream:
        json.dump(dict(model=model, decoding=decoding,
                       development_sha256=manifest["sha256"][path.name], results=result), stream)
    print(f"Wrote {len(result)} paired and vision-control results.", flush=True)


def screen_training_states(data, endpoint, model, output, per_task, rollouts, decoding):
    if per_task < 1 or rollouts < 2:
        raise ValueError("Screening needs states and at least two samples per state")
    manifest = json.loads((data / "manifest.json").read_text())
    path = data / "sft.parquet"
    if file_hash(path) != manifest["sha256"][path.name]:
        raise ValueError("Frozen training file changed")
    source = pq.read_table(path).to_pylist()
    rows = [row for task in TASKS for row in
            balance([r for r in source if r["task"] == task], per_task, set())]

    def sample(job):
        row, seed = job
        return request_result(row, endpoint, model, temperature=0.7, seed=seed,
                              constrained=decoding == "constrained")

    aggregates = defaultdict(Counter)
    mixed_states = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        replies = iter(executor.map(sample, ((row, 4700 + k) for row in rows for k in range(rollouts))))
        for row in rows:
            samples = [next(replies) for _ in range(rollouts)]
            correct = sum(r["correct"] for r in samples)
            formatted = sum(r["format"] for r in samples)
            category = "mixed" if 0 < correct < rollouts else "all_correct" if correct else "all_wrong"
            counts = aggregates[row["task"]]
            counts[category] += 1
            counts["formatted_responses"] += formatted
            counts["truncated_responses"] += sum(r["outcome"] == "length" for r in samples)
            if category == "mixed":
                mixed_states.append(dict(task=row["task"], case=row["case"], correct=correct))
    summary = dict(model=model, training_sha256=manifest["sha256"][path.name],
                   rollouts_per_state=rollouts, temperature=0.7, decoding=decoding, tasks=dict(aggregates))
    with output.open("x") as stream:
        json.dump(dict(summary=summary, mixed_training_states=mixed_states), stream)
    print(json.dumps(summary, indent=2), flush=True)


def audit_pair(base, tuned):
    def rows(report):
        values = report["results"]
        index = {(r["task"], r["case"], r["mode"]): r for r in values}
        if len(values) != len(index):
            raise ValueError("Repeated evaluation case")
        return index

    if (base["development_sha256"], base.get("decoding", "free")) != (
            tuned["development_sha256"], tuned.get("decoding", "free")):
        raise ValueError("Evaluation panels or decoding modes differ")
    left, right = rows(base), rows(tuned)
    if left.keys() != right.keys():
        raise ValueError("Evaluation case keys differ")
    groups = defaultdict(list)
    for key, a in left.items():
        b = right[key]
        if (a["patient"], a["evidence_sha256"], a["stratum"]) != (b["patient"], b["evidence_sha256"], b["stratum"]):
            raise ValueError("Pair evidence or identity differs")
        groups[key[0] if key[2] == "original" else "chest_image_masked"].append((a, b))
    report = {}
    for key, pairs in sorted(groups.items()):
        report[key] = dict(
            n=len(pairs), both_correct=sum(a["correct"] and b["correct"] for a, b in pairs),
            gained=sum(not a["correct"] and b["correct"] for a, b in pairs),
            lost=sum(a["correct"] and not b["correct"] for a, b in pairs),
        )
        for side, idx in (("base", 0), ("sft", 1)):
            column = [pair[idx] for pair in pairs]
            report[key][side] = dict(
                correct=sum(r["correct"] for r in column), valid_format=sum(r["format"] for r in column),
                truncated=sum(r["outcome"] == "length" for r in column),
                mean_output_tokens=round(sum(r["new_tokens"] for r in column) / len(column), 2),
                fields={f: sum(r["fields"][f] for r in column) for f in column[0]["fields"]},
                strata={s: {"n": sum(r["stratum"] == s for r in column),
                            "correct": sum(r["stratum"] == s and r["correct"] for r in column)}
                        for s in sorted({r["stratum"] for r in column})},
            )
    return dict(development_sha256=base["development_sha256"], tasks=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    build = commands.add_parser("freeze")
    for flag in ("source", "icustays", "previous", "output"):
        build.add_argument(f"--{flag}", required=True, type=Path)
    evaluation = commands.add_parser("eval")
    evaluation.add_argument("--data", required=True, type=Path)
    evaluation.add_argument("--endpoint", required=True)
    evaluation.add_argument("--model", required=True)
    evaluation.add_argument("--output", required=True, type=Path)
    evaluation.add_argument("--decoding", choices=["free", "constrained"], default="free")
    screen = commands.add_parser("screen")
    screen.add_argument("--data", required=True, type=Path)
    screen.add_argument("--endpoint", required=True)
    screen.add_argument("--model", required=True)
    screen.add_argument("--output", required=True, type=Path)
    screen.add_argument("--states-per-task", type=int, default=12)
    screen.add_argument("--rollouts", type=int, default=4)
    screen.add_argument("--decoding", choices=["free", "constrained"], default="free")
    comparison = commands.add_parser("compare")
    comparison.add_argument("--base", required=True, type=Path)
    comparison.add_argument("--sft", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze(args.source, args.icustays, args.previous, args.output)
    elif args.mode == "eval":
        evaluate(args.data, args.endpoint, args.model, args.output, args.decoding)
    elif args.mode == "screen":
        screen_training_states(args.data, args.endpoint, args.model, args.output, args.states_per_task,
                               args.rollouts, args.decoding)
    else:
        report = audit_pair(json.loads(args.base.read_text()), json.loads(args.sft.read_text()))
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
