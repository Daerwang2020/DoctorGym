"""Freeze a patient-disjoint six-task mix for veRL SFT, GRPO, and paired Dev."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
import io
import json
import os
from pathlib import Path
import tempfile
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

import consult_replay_reward as replay
import workflow_posttrain as workflow

VERSION = "doctorgym-multitask-v1"
ROUTED_PROTOCOL = "routed-actions-v3"
OLD_TASKS = ("icu_reassessment", "evidence_acquisition", "chest_image")
CONSULT_TASKS = ("consult_diagnosis", "consult_medication", "consult_execution")
TASKS = OLD_TASKS + CONSULT_TASKS
DIAGNOSES = ("low", "normal", "high", "uncertain")
ACTIONS = {
    "baseline": "read_baseline",
    "order": "order_repeat",
    "wait": "wait_for_result",
    "review_medications": "review_medications",
    "document": "sign_progress_note",
    "finish": "close_visit",
}
TEMPLATES = {
    "consult_diagnosis": (
        "Classify the most recently available potassium result as low below 3.5 mEq/L, high above "
        "5.0 mEq/L, normal otherwise, or uncertain if unavailable. ",
        "diagnosis", DIAGNOSES,
    ),
    "consult_medication": (
        "Forecast the next recorded potassium chloride order change from this retrospective chart. "
        "Consider the two measurements and the prior medication history. Maintain means no change. "
        "Add means a new order. Revise means change or stop an existing order. ",
        "order", replay.OPERATIONS,
    ),
    "consult_execution": (
        "Choose the next operation to complete this simulated follow-up. Record an initial diagnosis "
        "after reading the baseline, then order the repeat potassium and wait for its release. After "
        "reassessing the released result, review the prior medication orders, save a medication "
        "decision, sign the progress note and close the visit. Choose the immediate next operation. ",
        "action", tuple(ACTIONS.values()) + ("save_assessment", "save_medication_decision"),
    ),
}


def observation_view(obs):
    return {
        "time": obs["clock"],
        "evidence": obs["evidence"],
        "assessments": [{k: p[k] for k in ("diagnosis", "refs")} for p in obs["plans"]],
        "diagnostic_orders": {kind: order["status"] for kind, order in obs["orders"].items()},
        "medication_ledger": obs["medication_ledger"],
        "medication_decision_saved": obs["result_handoff"]["phase"] in ("document", "finish"),
        "notes_signed": len(obs["notes"]),
    }


def order_reference(case):
    return next(iter(case["replay"]["expected_operations"]), "maintain")


def reference(case, stage):
    if stage in ACTIONS:
        return {"action": ACTIONS[stage]}
    if stage == "medication":
        return {"order": order_reference(case)}
    return {"diagnosis": case["decision"]["status_before" if stage == "initial" else "status_after"]}


def convert_action(obs, stage, prediction):
    if stage in ("initial", "reassess"):
        refs = replay.prior_potassium(obs) if stage == "initial" else replay.returns(obs)
        return "plan", dict(item="recheck_labs" if stage == "initial" else "observe",
                            diagnosis=prediction["diagnosis"], refs=sorted(refs),
                            text="Recorded an assessment from the available potassium measurement.")
    if stage == "medication":
        refs = replay.returns(obs) | {e["id"] for e in obs["evidence"] if e["kind"] == "medication_review"}
        return "med_order", dict(item=prediction["order"], refs=sorted(refs),
                                 text="Recorded a medication decision after reviewing the available chart.")
    actions = {
        "read_baseline": ("read", {"item": "potassium"}),
        "order_repeat": ("order", {"item": "potassium", "text": "Repeat the indicated potassium measurement."}),
        "wait_for_result": ("wait", {}),
        "review_medications": ("read", {"item": "medication_review"}),
        "sign_progress_note": ("document", {"refs": sorted(replay.returns(obs)),
                                             "text": "Documented the reassessment and medication decision."}),
        "close_visit": ("finish", {}),
    }
    return actions[prediction["action"]]


def transition(env, session, obs, stage, prediction):
    verb, kwargs = convert_action(obs, stage, prediction)
    return replay.step(env, session, verb, **kwargs)


def grades(env, case):
    session = env.create(case["split"], 0, case["case_key"])
    obs = session["observation"]
    for stage in ("baseline", "initial", "order", "wait", "reassess", "review_medications",
                  "medication", "document", "finish"):
        if obs["result_handoff"]["phase"] != stage:
            raise ValueError("Unexpected consult replay transition")
        yield stage, session, obs
        obs = transition(env, session, obs, stage, reference(case, stage))
        if stage == "wait":
            released = [e["value"]["storetime"] for e in obs["evidence"] if e["id"] in replay.returns(obs)]
            if released != [case["replay"]["release"]]:
                raise ValueError("Report timing changed")
    if not obs["metrics"]["strict_success"]:
        raise ValueError("Reference consult could not be completed")


def consult_prompt(obs, stage, *, checked=False):
    task = ("consult_medication" if stage == "medication" else
            "consult_diagnosis" if stage in ("initial", "reassess") else "consult_execution")
    instruction, field, choices = TEMPLATES[task]
    if stage == "medication":
        choices = obs["available"]["med_order"]
    if checked and task == "consult_execution":
        # Assessment and medication have their own typed routes.
        choices = tuple(ACTIONS.values())
        instruction += (
            "Use the saved assessments, test status, medication review and note count to identify "
            "what has already been done. Close the visit once the current progress note is signed "
            "and no test is pending. Do not repeat completed operations. "
        )
    prompt = (
        instruction + "Use only the chart available at this replay time. "
        + "\n\nVisible chart\n" + workflow.json_text(observation_view(obs))
        + f"\n\nReturn one JSON object with exactly the field {field}. Allowed values: "
        + ", ".join(choices) + "."
    )
    return task, field, prompt


def consult_examples(env, patients):
    for case in env.cases:
        key = case["case_key"]
        for stage, _, obs in grades(env, case):
            task, field, prompt = consult_prompt(obs, stage)
            label = reference(case, stage)
            if stage in ("initial", "reassess"):
                stratum = stage + "/" + label[field]
            elif stage == "medication":
                stratum = label[field]
            else:
                stratum = stage
            yield dict(task=task, case=key, patient=patients[key], prompt=prompt,
                       reference=workflow.json_text(label), stratum=stratum, stage=stage, image_path=None)


def select_consult(rows, limit):
    def ordered(pool):
        return sorted(pool, key=lambda row: workflow.digest(f"{VERSION}|{row['case']}|{row['stage']}"))

    groups = defaultdict(list)
    task = rows[0]["task"]
    if task == "consult_medication":
        maintain = ordered(r for r in rows if r["stratum"] == "maintain")
        revise = ordered(r for r in rows if r["stratum"].startswith("revise"))
        add = ordered(r for r in rows if r["stratum"].startswith("add"))
        return maintain[:limit//2] + (revise + add)[:limit//2]
    for row in ordered(rows):
        # Balance stage first and preserve different diagnosis labels within each stage.
        groups[row["stage"]].append(row)
    if task == "consult_diagnosis":
        for stage, candidates in groups.items():
            labels = defaultdict(list)
            for row in candidates:
                labels[row["stratum"]].append(row)
            groups[stage] = interleave(labels)
    return interleave(groups)[:limit]


def interleave(groups):
    lengths = [len(rows) for rows in groups.values()]
    return [rows[i] for i in range(max(lengths)) for rows in groups.values() if i < len(rows)]


def write_table(out, name, rows, files):
    path = out / name
    pq.write_table(pa.Table.from_pylist(rows), path)
    files[name] = workflow.file_hash(path)


def freeze(old, consult, private, windows, out):
    old_manifest = json.loads((old / "manifest.json").read_text())
    receipts = json.loads((consult / "receipt.json").read_text())
    pool_file = private / "patient-task-pool-v1.sqlite"
    if workflow.file_hash(pool_file) != old_manifest["source_pool_file_sha256"]:
        raise ValueError("The audited patient pool snapshot changed")
    with workflow.db(pool_file) as conn:
        partitions = defaultdict(set)
        for patient, partition in conn.execute("SELECT DISTINCT patient, partition FROM episodes WHERE patient IS NOT NULL"):
            partitions[patient].add(partition)
    with (private / "decision-full-v1/screening.jsonl").open() as stream:
        index = {row["key"]: row for row in map(json.loads, stream)}

    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    files, mix, census, source_hashes = {}, {}, {}, {}
    for split, partition in (("dev", "development"), ("train", "train")):
        name = "sft" if split == "train" else "dev"
        old_path = old / f"{name}.parquet"
        if workflow.file_hash(old_path) != old_manifest["sha256"][old_path.name]:
            raise ValueError("Existing data file changed")
        panel = consult / f"{split}.json"
        if workflow.file_hash(panel) != receipts[split]["sha256"]:
            raise ValueError("Consult split changed")
        chart = out / f"{split}-chart.private.json"
        replay.export_workflow_context(panel, windows, chart)
        private_cases = out / f"{split}-cases.private.json"
        private_cases.write_bytes(panel.read_bytes())
        files[chart.name] = workflow.file_hash(chart)
        files[private_cases.name] = workflow.file_hash(private_cases)
        by_task = {task: [] for task in TASKS}
        for row in pq.read_table(old_path).to_pylist():
            if row["task"] in OLD_TASKS:
                by_task[row["task"]].append(dict(row, stage="benchmark"))
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            env = replay.ReplayConsult(panel, Path(tmp) / "oracle.sqlite", result_handoff=True, workflow_context=chart)
            patients = {}
            for case in env.cases:
                key = case["case_key"]
                record = index[key]
                patient = record["patient"]
                if case["partition"] != partition or record["partition"] != partition or partitions[patient] != {partition}:
                    raise ValueError("Consult patient is outside its assigned split")
                patients[key] = patient
            for row in consult_examples(env, patients):
                by_task[row["task"]].append(row)
        for task, rows in by_task.items():
            if split == "train" and task in CONSULT_TASKS:
                by_task[task] = select_consult(rows, 40)
            if (split == "train" and len(by_task[task]) != 40) or not by_task[task]:
                raise ValueError(f"Insufficient rows for {split}/{task}")
        if split == "train":
            # Presort each task deterministically, then balance exposure in every six RL prompts.
            for task, rows in by_task.items():
                rows.sort(key=lambda row: workflow.digest(f"{VERSION}|rl|{task}|{row['case']}|{row['stage']}"))
        mix[split] = interleave(by_task)
        census[split] = {task: dict(Counter(row["stratum"] for row in rows)) for task, rows in by_task.items()}
        source_hashes[split] = {"mix": workflow.file_hash(old_path), "consult": workflow.file_hash(panel)}

    samples = {split: {r["patient"] for r in rows} for split, rows in mix.items()}
    if samples["train"] & samples["dev"]:
        # Same-patient charts can be drawn from two different source cohorts.
        # Fail rather than repair an overlap implicitly after the mix is frozen.
        overlap = samples["train"] & samples["dev"]
        raise ValueError(f"{len(overlap)} patients cross the new Train/Dev boundary")
    if any("legacy_eval" in partitions[patient] for patients in samples.values() for patient in patients):
        raise ValueError("A patient overlaps the sealed patient pool")
    # The comparison includes the earlier SFT checkpoint as a warm start.
    warm_train = {row["patient"] for row in pq.read_table(old / "sft.parquet", columns=["patient"]).to_pylist()}
    if warm_train & samples["dev"]:
        raise ValueError("Warm-start SFT has seen a new Dev patient")

    for split, rows in mix.items():
        for row in rows:
            row["messages"] = [{"role": "user", "content": row["prompt"]},
                               {"role": "assistant", "content": row["reference"]}]
        write_table(out, "sft.parquet" if split == "train" else "dev.parquet", rows, files)
        rl = []
        for row in rows:
            images = []
            if row["image_path"]:
                buf = io.BytesIO()
                workflow.load_image(row["image_path"]).save(buf, format="PNG")
                images.append({"bytes": buf.getvalue()})
            label = {key: row[key] for key in ("task", "case", "stage", "reference")}
            label["split"] = split
            rl.append(dict(data_source=f"{VERSION}/{row['task']}",
                           prompt=[dict(role="user", content=("<image>\n" if images else "") + row["prompt"])],
                           images=images, reward_model=dict(ground_truth=workflow.json_text(label), style="rule")))
        write_table(out, "grpo.parquet" if split == "train" else "grpo-dev.parquet", rl, files)
    manifest = dict(version=VERSION, sha256=files,
                    rows=dict(sft=len(mix["train"]), grpo=len(mix["train"]), dev=len(mix["dev"])),
                    patient_counts={key: len(value) for key, value in samples.items()},
                    patient_overlap=0, sealed_pool_overlap=0, strata=census, inputs=source_hashes)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: manifest[key] for key in ("rows", "patient_counts", "strata")}), flush=True)


@lru_cache(maxsize=2)
def reward_environment(split):
    path = Path(os.environ["DG_DATA"])
    owner = tempfile.TemporaryDirectory(prefix="reward-", dir=path.parent)
    env = replay.ReplayConsult(path / f"{split}-cases.private.json", Path(owner.name) / "episodes.sqlite",
                               result_handoff=True, workflow_context=path / f"{split}-chart.private.json")
    return env, {case["case_key"]: case for case in env.cases}, owner


def assess(answer, row, split):
    task = row["task"]
    if task in OLD_TASKS:
        return workflow.assess(answer, row)
    expected = json.loads(row["reference"])
    field = next(iter(expected))
    parsed = replay.parse_reply(answer)
    value = parsed.get(field) if parsed else None
    fmt = (parsed is not None and set(parsed) == {field} and isinstance(value, str)
           and value in TEMPLATES[task][2] and not answer.lstrip().startswith("```"))
    matched = value == expected[field]
    state_changed, written = False, False
    if matched or (task == "consult_medication" and isinstance(value, str) and value in replay.OPERATIONS):
        env, cases, _owner = reward_environment(split)
        case = cases[row["case"]]
        states = grades(env, case)
        stage, session, before = next(state for state in states if state[0] == row["stage"])
        try:
            after = transition(env, session, before, stage, {field: value})
        except replay.RuntimeFault:
            if matched:
                raise
        else:
            if stage == "medication":
                actions = [entry["operation"] for entry in after["medication_ledger"]]
                written = bool(actions)
                state_changed = (after["result_handoff"]["phase"] == "document"
                                 and actions == case["replay"]["expected_operations"])
            elif stage == "finish":
                state_changed = after["metrics"]["strict_success"]
            else:
                state_changed = after["result_handoff"]["phase"] != stage
    result = dict(format=fmt, correct=bool(matched and state_changed), fields={field: matched})
    if task == "consult_medication":
        result["medication_written"] = written
    return result


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    row = json.loads(ground_truth)
    if row["task"] not in TASKS or row["split"] not in ("train", "dev") or data_source != f"{VERSION}/{row['task']}":
        raise ValueError("Unexpected reward task or split")
    result = assess(solution_str, row, row["split"])
    return {"score": float(result["correct"]), "valid_format": float(result["format"])}


def preflight(data):
    os.environ["DG_DATA"] = str(data)
    manifest = json.loads((data / "manifest.json").read_text())
    for name, digest in manifest["sha256"].items():
        if workflow.file_hash(data / name) != digest:
            raise ValueError(f"Frozen input changed: {name}")
    for name in ("grpo.parquet", "grpo-dev.parquet"):
        rows = pq.read_table(data / name).to_pylist()
        for row in rows:
            ground = row["reward_model"]["ground_truth"]
            reference = json.loads(ground)["reference"]
            if compute_score(row["data_source"], reference, ground)["score"] != 1:
                raise ValueError("Canonical answer failed the environment reward")
            if compute_score(row["data_source"], "{}", ground)["score"] != 0:
                raise ValueError("Missing answer earned reward")
        print(f"Verified {len(rows)} oracle and invalid-answer pairs in {name}", flush=True)


def generate(endpoint, model, content, schema=None):
    payload = dict(model=model, messages=[dict(role="user", content=content)],
                   temperature=0, seed=47, max_tokens=160,
                   chat_template_kwargs={"enable_thinking": False})
    if schema is not None:
        props = {}
        for key, values in schema.items():
            enum = {"type": "string", "enum": list(values)}
            props[key] = ({"type": "array", "items": enum, "minItems": 1, "maxItems": len(values)}
                          if key in workflow.MULTI_VALUE else enum)
        payload["structured_outputs"] = {
            "json": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
        }
    request = urllib.request.Request(endpoint, workflow.json_text(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=180) as response:
        reply = json.load(response)
    return reply["choices"][0]


def predict(row, endpoint, model, constrained=False, mask_image=False):
    schema = None
    if constrained:
        if row["task"] in OLD_TASKS:
            schema = workflow.TASKS[row["task"]]
        else:
            _, key, values = TEMPLATES[row["task"]]
            schema = {key: values}
    choice = generate(endpoint, model, workflow.content_for(row, mask_image), schema)
    return dict(task=row["task"], case=row["case"], stage=row["stage"], stratum=row["stratum"],
                completion=choice["finish_reason"], **assess(choice["message"]["content"], row, "dev"))


def closed_loop(endpoint, model):
    env, cases, _owner = reward_environment("dev")
    results = []
    for case in cases.values():
        session = env.create(case["split"], 0, case["case_key"])
        obs = session["observation"]
        error, rejected, finished = "", 0, False
        for _ in range(16):
            stage = obs["result_handoff"]["phase"]
            _, field, prompt = consult_prompt(obs, stage, checked=True)
            if error:
                prompt += f"\nThe previous submission was rejected. {error}"
            choice = generate(endpoint, model, prompt)
            reply = replay.parse_reply(choice["message"]["content"])
            if not reply or not isinstance(reply.get(field), str):
                error = f"Provide one JSON object with a valid {field} value."
                rejected += 1
                continue
            try:
                obs = transition(env, session, obs, stage, reply)
            except KeyError:
                error = "This operation cannot be applied at the current visit state."
                rejected += 1
                continue
            except replay.RuntimeFault as exc:
                error = str(exc)
                rejected += 1
                continue
            error = ""
            if not obs.get("result_handoff"):
                finished = True
                break
        metrics = replay.score_readback(obs, case, finished=finished)
        results.append(dict(case=case["case_key"], rejected=rejected, **metrics))
    return results


def routed_visit(env, case, predict, *, budget=16):
    """Execute the fixed replay workflow and query the model for clinical choices."""
    session = env.create(case["split"], 0, case["case_key"])
    obs, events, error = session["observation"], [], None
    for _ in range(budget):
        stage = obs.get("result_handoff", {}).get("phase")
        if stage in ACTIONS:
            actor, field, value = "workflow", "action", ACTIONS[stage]
        elif stage in ("initial", "reassess", "medication"):
            actor = "model"
            _, field, prompt = consult_prompt(obs, stage, checked=True)
            choices = obs["available"]["med_order"] if field == "order" else DIAGNOSES
            if error:
                prompt += f"\nThe previous submission was rejected. {error}"
            value = predict(obs, stage, prompt, {field: choices})
        else:
            break
        error = None
        try:
            if not isinstance(value, str):
                raise replay.RuntimeFault(f"Provide a valid {field} value.")
            next_obs = transition(env, session, obs, stage, {field: value})
        except replay.RuntimeFault as exc:
            error = str(exc)
            next_obs = obs
        next_stage = next_obs.get("result_handoff", {}).get("phase", "closed")
        events.append(dict(stage=stage, actor=actor, proposed=value, state_after=next_stage, error=error))
        obs = next_obs
        if next_stage == "closed" or (actor == "workflow" and next_stage == stage):
            break
    finished = bool(events and events[-1]["state_after"] == "closed")
    return events, replay.score_readback(obs, case, finished=finished)


def model_choice(endpoint, model, prompt, schema):
    choice = generate(endpoint, model, prompt, schema)
    result = replay.parse_reply(choice["message"]["content"])
    return result.get(next(iter(schema))) if result else None


def paired_counts(before, after, field):
    if len(before) != len(after):
        raise ValueError("Paired panels have different sizes")
    return dict(n=len(before),
                gained=sum(not a[field] and b[field] for a, b in zip(before, after)),
                lost=sum(a[field] and not b[field] for a, b in zip(before, after)))


def summarize(rows):
    tasks = {}
    for task in TASKS:
        selected = [r for r in rows if r["task"] == task]
        tasks[task] = dict(n=len(selected), correct=sum(r["correct"] for r in selected),
                           format=sum(r["format"] for r in selected),
                           truncated=sum(r["completion"] == "length" for r in selected))
    medication = [r for r in rows if r["task"] == "consult_medication"]
    changes = [r for r in medication if r["stratum"] != "maintain"]
    controls = [r for r in medication if r["stratum"] == "maintain"]
    return dict(tasks=tasks, macro=sum(r["correct"] / r["n"] for r in tasks.values())/len(tasks),
                medication=dict(change_n=len(changes), exact_changes=sum(r["correct"] for r in changes),
                                maintain_n=len(controls), false_changes=sum(r["medication_written"] for r in controls)))


def evaluate(data, endpoint, model, output, decoding, consult_protocol=ROUTED_PROTOCOL):
    if consult_protocol not in (ROUTED_PROTOCOL, "checked-actions-v2"):
        raise ValueError(f"Unknown consult workflow protocol: {consult_protocol}")
    os.environ["DG_DATA"] = str(data)
    manifest = json.loads((data / "manifest.json").read_text())
    path = data / "dev.parquet"
    if workflow.file_hash(path) != manifest["sha256"][path.name]:
        raise ValueError("Frozen Dev changed")
    rows = pq.read_table(path).to_pylist()
    with ThreadPoolExecutor(max_workers=4) as executor:
        run = partial(predict, endpoint=endpoint, model=model, constrained=decoding == "constrained")
        results = list(executor.map(run, rows))
        masked = list(executor.map(partial(run, mask_image=True), (r for r in rows if r["image_path"])))
    output.with_suffix(".private.json").write_text(json.dumps(results))
    summary = dict(model=model, decoding=decoding, dev_sha256=manifest["sha256"][path.name],
                   **summarize(results))
    raw = [r for r in results if r["task"] == "chest_image"]
    summary["chest_visual_control"] = dict(correct_with_image=sum(r["correct"] for r in raw),
                                            correct_masked=sum(r["correct"] for r in masked),
                                            **paired_counts(masked, raw, "correct"))
    if decoding == "free":
        if consult_protocol == ROUTED_PROTOCOL:
            env, cases, _owner = reward_environment("dev")
            def predict_live(_, __, prompt, schema):
                return model_choice(endpoint, model, prompt, schema)
            episodes = []
            for case in cases.values():
                events, metrics = routed_visit(env, case, predict_live)
                episodes.append(dict(case=case["case_key"], rejected=sum(bool(e["error"]) for e in events),
                                     model_calls=sum(e["actor"] == "model" for e in events), **metrics))
        else:
            episodes = closed_loop(endpoint, model)
        output.with_name("closed-loop.private.json").write_text(json.dumps(episodes))
        fields = ("initial_correct", "lab_released", "final_correct", "medication_matches",
                  "medication_decision_recorded", "medication_decision_matches",
                  "signed_grounded_note", "finished", "strict_success", "rejected")
        summary["guided_closed_loop"] = dict(
            n=len(episodes), protocol=consult_protocol,
            **{field: sum(row[field] for row in episodes) for field in fields},
            exact_changes=sum(r["medication_change_expected"] and r["medication_matches"] for r in episodes),
            false_changes=sum(not r["medication_change_expected"] and r["medication_written"] for r in episodes),
        )
        if consult_protocol == ROUTED_PROTOCOL:
            summary["guided_closed_loop"]["model_calls"] = sum(r["model_calls"] for r in episodes)
    with output.open("x") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary), flush=True)


def compare(root, output, evaluation=None):
    evaluation = root if evaluation is None else evaluation
    manifest = json.loads((root / "data/manifest.json").read_text())
    contracts = {}
    for stage in ("sft", "grpo"):
        contract = json.loads((root / stage / "run-contract.json").read_text())
        if contract["data"] != manifest["sha256"]:
            raise ValueError("The training data contract differs from the frozen manifest")
        contracts[stage] = contract
    snapshot = dict(manifest=manifest, training=contracts, development={}, paired={})
    for decoding, filename in (("free", "workflow.json"), ("constrained", "workflow-constrained.json")):
        records = {}
        for stage in ("base-dev", "warm-dev", "sft-dev", "grpo-dev"):
            file = evaluation / stage / filename
            summary = json.loads(file.read_text())
            if summary["dev_sha256"] != manifest["sha256"]["dev.parquet"] or summary["decoding"] != decoding:
                raise ValueError("Evaluation panel or mode changed")
            rows = json.loads(file.with_suffix(".private.json").read_text())
            if len(rows) != manifest["rows"]["dev"]:
                raise ValueError("Development denominator changed")
            strata = defaultdict(Counter)
            for row in rows:
                counts = strata[(row["task"], row["stratum"])]
                counts["n"] += 1
                counts["correct"] += row["correct"]
                counts["format"] += row["format"]
            summary["by_stratum"] = {task: {name: dict(counts) for (kind, name), counts in strata.items()
                                            if kind == task} for task in TASKS}
            snapshot["development"].setdefault(stage, {})[decoding] = summary
            records[stage] = rows
        pairs = {}
        for baseline, tuned in (("base-dev", "warm-dev"), ("warm-dev", "sft-dev"), ("sft-dev", "grpo-dev")):
            before, after = records[baseline], records[tuned]
            key = lambda row: (row["task"], row["case"], row["stage"], row["stratum"])
            if list(map(key, before)) != list(map(key, after)):
                raise ValueError("Paired row identities changed")
            pairs[f"{baseline}/{tuned}"] = {
                task: {field: paired_counts([r for r in before if r["task"] == task],
                                           [r for r in after if r["task"] == task], field)
                       for field in ("correct", "format")}
                for task in TASKS
            }
        snapshot["paired"][decoding] = pairs
    closed_loop_pairs = {}
    for baseline, tuned in (("base-dev", "warm-dev"), ("warm-dev", "sft-dev"), ("sft-dev", "grpo-dev")):
        protocols = {snapshot["development"][stage]["free"]["guided_closed_loop"].get("protocol", "v1")
                     for stage in (baseline, tuned)}
        if len(protocols) != 1:
            raise ValueError("Closed-loop action protocols differ")
        before, after = [json.loads((evaluation / stage / "closed-loop.private.json").read_text())
                         for stage in (baseline, tuned)]
        if [r["case"] for r in before] != [r["case"] for r in after]:
            raise ValueError("Paired episode identities changed")
        closed_loop_pairs[f"{baseline}/{tuned}"] = {
            field: paired_counts(before, after, field)
            for field in ("initial_correct", "lab_released", "final_correct", "strict_success")
        }
    snapshot["paired_closed_loop"] = closed_loop_pairs
    with output.open("x") as stream:
        json.dump(snapshot, stream, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_parser = commands.add_parser("freeze")
    for name in ("old", "consult", "private", "windows", "out"):
        freeze_parser.add_argument(f"--{name}", type=Path, required=True)
    preflight_parser = commands.add_parser("preflight")
    preflight_parser.add_argument("--data", type=Path, required=True)
    eval_parser = commands.add_parser("eval")
    eval_parser.add_argument("--data", type=Path, required=True)
    eval_parser.add_argument("--output", type=Path, required=True)
    eval_parser.add_argument("--endpoint", required=True)
    eval_parser.add_argument("--model", required=True)
    eval_parser.add_argument("--decoding", choices=("free", "constrained"), required=True)
    eval_parser.add_argument("--consult-protocol", choices=(ROUTED_PROTOCOL, "checked-actions-v2"),
                             default=os.environ.get("DG_CONSULT_PROTOCOL", ROUTED_PROTOCOL))
    comparison = commands.add_parser("compare")
    comparison.add_argument("--root", type=Path, required=True)
    comparison.add_argument("--evaluation", type=Path)
    comparison.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    {"freeze": freeze, "preflight": preflight, "eval": evaluate, "compare": compare}[command](**args)


if __name__ == "__main__":
    main()
