"""Prepare and evaluate DoctorGym's fixed-evidence SFT → veRL OPD pilot."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.parse import urlparse
from urllib.request import Request, build_opener, ProxyHandler

SOURCE = "doctorgym-potassium-replay-v1"
DIAGNOSES = {"low", "normal", "high", "uncertain"}
PLANS = {"observe", "recheck_labs", "review_respiratory_status"}
OBSERVATION = ("clock", "ward", "brief", "evidence", "plans", "orders")
OPENER = build_opener(ProxyHandler({}))
OUTPUT_CONTRACT = """Output contract:
Return exactly one raw JSON object, with no Markdown fences, headings or surrounding prose.
Use these four keys only: diagnosis, plan, orders, text.
- diagnosis: exactly one of "low", "normal", "high", "uncertain". Use the label alone, with no numbers or explanation.
- plan: exactly one of "observe", "recheck_labs", "review_respiratory_status".
- orders: a JSON array with at most one exact string from optional_orders. If none, use [].
- text: a single short evidence sentence, at most 230 characters.
Start your answer with { and end it with }."""


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def messages(state, phase, orders):
    facts = {key: state[key] for key in OBSERVATION if key in state}
    if phase == "reassessment":
        task = "Reassess after the released potassium result and propose any extra order from the list."
    else:
        task = "Assess the currently available chart before the scheduled potassium recheck."
    prompt = (
        "Research simulation of ICU care after loop diuretic. Use only the visible chart. "
        "Classify potassium low below 3.5 mEq/L, high above 5.0, normal otherwise, "
        "or uncertain if unavailable. " + task +
        " Return one JSON object with diagnosis, plan, orders and text. "
        "Use one of observe, recheck_labs or review_respiratory_status for plan. "
        "Use at most one listed order and a short explanation grounded in available evidence.\n" +
        json.dumps({"phase": phase, "optional_orders": orders, "chart": facts},
                   ensure_ascii=False, separators=(",", ":"))
    )
    return [{"role": "user", "content": prompt}]


def with_output_contract(turns):
    user = turns[0]
    if user["role"] != "user" or user["content"].endswith(OUTPUT_CONTRACT):
        raise ValueError("Expected a frozen user prompt without an output contract")
    return [dict(user, content=user["content"] + "\n\n" + OUTPUT_CONTRACT), *turns[1:]]


def parse_answer(text, orders, plans=PLANS):
    answer = json.loads(text)
    if not isinstance(answer, dict) or set(answer) != {"diagnosis", "plan", "text", "orders"}:
        raise ValueError("Expected the four decision keys")
    if (str(answer["diagnosis"]) not in DIAGNOSES or str(answer["plan"]) not in plans
            or not isinstance(answer["text"], str) or not 0 < len(answer["text"].strip()) <= 230
            or not isinstance(answer["orders"], list) or len(answer["orders"]) > 1
            or any(item not in orders for item in answer["orders"])):
        raise ValueError("Invalid decision fields")
    return answer


def decision_schema(orders, plans=PLANS):
    return dict(type="object", additionalProperties=False,
                required=["diagnosis", "plan", "text", "orders"],
                properties=dict(diagnosis=dict(type="string", enum=sorted(DIAGNOSES)),
                                plan=dict(type="string", enum=sorted(plans)),
                                text=dict(type="string", minLength=1, maxLength=230),
                                orders=dict(type="array", items=dict(type="string", enum=orders or ["none"]),
                                            maxItems=int(bool(orders)))))


def ground_truth(value):
    return json.loads(value) if isinstance(value, str) else value


def assess_reply(text, target):
    raw = text.strip()
    lines = raw.splitlines()
    if len(lines) >= 3 and lines[0].lower() in ("```", "```json") and lines[-1] == "```":
        raw = "\n".join(lines[1:-1])
    try:
        decoded = json.loads(raw)
    except (ValueError, TypeError):
        decoded = None
    diagnosis = decoded.get("diagnosis") if isinstance(decoded, dict) else None
    diagnosis = diagnosis if isinstance(diagnosis, str) and diagnosis in DIAGNOSES else None
    try:
        answer = parse_answer(raw, target["optional_orders"], target.get("plans", PLANS))
    except (ValueError, TypeError):
        answer = None
    valid = answer is not None
    result = dict(valid=valid, strict_json=valid and raw == text.strip(),
                  correct=valid and diagnosis == target["status"],
                  diagnosis_correct=diagnosis == target["status"], diagnosis=diagnosis)
    if "expected_actions" in target:
        expected = target["expected_actions"]
        action = answer["orders"] if valid else None
        plan = "change_orders" if expected else "keep_orders"
        result.update(order_correct=action == expected,
                      plan_correct=valid and answer["plan"] == plan,
                      orders=action, expected_actions=expected)
        result["correct"] = result["correct"] and result["order_correct"] and result["plan_correct"]
    return result


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """veRL auxiliary validation reward for the frozen decision target."""
    if data_source != SOURCE:
        raise ValueError(f"Unexpected reward data source: {data_source}")
    if not isinstance(solution_str, str):
        return 0.0
    target = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    judged = assess_reply(solution_str, target)
    return float(judged["strict_json"] and judged["correct"])


def example(prompt, key, phase, status, orders):
    target = {"status": status, "optional_orders": orders}
    return dict(prompt=prompt, data_source=SOURCE, reward_model=dict(style="rule", ground_truth=json.dumps(target)),
                extra_info=dict(index=f"{key}/{phase}", case=key, phase=phase))


def episode_rows(episode, reference):
    trace = episode["trace"]
    plans = [i for i, step in enumerate(trace) if step["action"]["type"] == "plan"]
    if (episode["case"] != reference["key"] or episode["partition"] != reference["partition"]
            or not episode["metrics"]["workflow_complete"] or len(plans) < 2 or plans[0] < 1
            or trace[-1]["action"]["type"] != "finish"
            or not trace[-1]["observed"]["completed"]):
        raise ValueError("Incomplete replay or provenance mismatch")
    rows = []
    for phase, position, answer, status in zip(
            ("initial", "reassessment"), plans[:2], (episode["pre"], episode["post"]),
            (reference["status_before"], reference["status_after"])):
        state = trace[position-1]["observed"]
        reports = [item["value"] for item in state["evidence"] if item["kind"] == "report_potassium"]
        if phase == "initial":
            if reports or state["clock"] != reference["cut"]:
                raise ValueError("Initial evaluation state includes future evidence or the wrong cut")
            orders = []
        else:
            release = reference["first"]
            if not reports or reports[-1].get("valuenum") != release["valuenum"] or state["clock"] < release["storetime"]:
                raise ValueError("Reassessment lacks the expected released potassium")
            orders = [item for item in ("creatinine", "glucose") if item in state["available"]["order"]]
        text = json.dumps(answer, ensure_ascii=False, separators=(",", ":"))
        parse_answer(text, orders)
        rows.append((example(messages(state, phase, orders), reference["key"], phase, status, orders), text))
    return rows


def publish(output, rows, metadata):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if output.exists():
        raise FileExistsError("Use a fresh data snapshot directory")
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "data"
        staged.mkdir(mode=0o700)
        for name, dataset in rows.items():
            if not dataset:
                raise ValueError(f"Empty {name} split")
            pq.write_table(pa.Table.from_pylist(dataset), staged / f"{name}.parquet")
        manifest = dict(metadata, rows={name: len(data) for name, data in rows.items()},
                        sha256={p.name: sha(p) for p in sorted(staged.glob("*.parquet"))})
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staged.rename(output)
    print(json.dumps(manifest, indent=2), flush=True)


def add_output_contract(data, output):
    import pyarrow.parquet as pq

    manifest = read(data / "manifest.json")
    rows = {}
    for split, key in (("sft", "messages"), ("opd", "prompt"), ("dev", "prompt")):
        path = data / f"{split}.parquet"
        if sha(path) != manifest["sha256"][path.name]:
            raise ValueError(f"Frozen data changed: {path.name}")
        rows[split] = pq.read_table(path).to_pylist()
        for row in rows[split]:
            row[key] = with_output_contract(row[key])
    manifest.update(prompt_protocol="explicit-json-v2", parent_sha256=manifest["sha256"])
    publish(output, rows, manifest)


def prepare(args):
    from decision_training import RECHECK_SHA256, ROSTER_SHA256, load_cases
    from eval_decision import run

    roster = args.data_dir.parent / "evaluation-v1.jsonl"
    heldout = args.data_dir / "heldout-panel.json"
    if sha(roster) != ROSTER_SHA256 or sha(heldout) != RECHECK_SHA256:
        raise ValueError("Frozen release digest differs")
    cases, screening = load_cases(args.data_dir)
    grouped = {case["case_key"]: case for case in cases}
    collection = read(args.collection / "collection.json")
    partitions = collection["cases"]
    train_pairs = [row["pair"] for row in collection["pairs"] if row["partition"] == "train"]
    train = [key for pair in train_pairs for key in pair]
    dev = sorted(key for key, part in partitions.items() if part == "development")
    selected = train + dev
    if (not 1 <= args.sft_pairs < len(train_pairs) or len(set(selected)) != len(selected)
            or set(selected) != set(partitions) or set(selected).intersection(read(heldout))
            or len({screening[k]["patient"] for k in selected}) != len(selected)
            or any(grouped[k]["partition"] != part or screening[k]["partition"] != part
                   for k, part in partitions.items())
            or any(partitions[k] != "train" for k in train)):
        raise ValueError("Training or Dev selection violates the frozen patient partitions")
    if urlparse(args.env).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Use the authorized loopback environment")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.dev_traces.mkdir(parents=True, exist_ok=True, mode=0o700)
    replay_args = SimpleNamespace(env=args.env, model="DoctorGym-rule")

    def dev_trace(key):
        return run(replay_args, grouped[key], "rule", args.dev_traces)

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        dev_episodes = list(executor.map(dev_trace, dev))
    rows = {"sft": [], "opd": [], "dev": []}
    rejected = 0
    n_sft = 2 * args.sft_pairs
    teacher = read(args.proposals / "summary.json")
    if teacher["partition"] != "train":
        raise ValueError("Teacher proposals must be Train-only")
    for i, key in enumerate(train):
        receipt = read(args.proposals / f"{key}-model.json")
        if receipt["model"] != teacher["model"] or receipt.get("pixels"):
            raise ValueError("Fixed-evidence proposal identity differs")
        pairs = episode_rows(receipt, screening[key])
        if i >= n_sft:
            rows["opd"].extend(row for row, _ in pairs)
        elif all(compute_score(SOURCE, text, row["reward_model"]["ground_truth"]) for row, text in pairs):
            for row, text in pairs:
                rows["sft"].append(dict(messages=[*row["prompt"], dict(role="assistant", content=text)],
                                        enable_thinking=False, extra_info=row["extra_info"]))
        else:
            rejected += 1
    for key, receipt in zip(dev, dev_episodes):
        rows["dev"].extend(row for row, _ in episode_rows(receipt, screening[key]))
    publish(args.output, rows, dict(dataset=SOURCE, scope="restricted_fixed_evidence",
            clinician_adjudicated=False, teacher=teacher["model"], teacher_proposals=len(train),
            rejected_sft_episodes=rejected, rejected_sft_criterion="requires both biochemical classifications",
            patients={k: len({r["extra_info"]["case"] for r in v}) for k, v in rows.items()},
            heldout_patients_used=0, roster_sha256=ROSTER_SHA256, heldout_sha256=RECHECK_SHA256))


def smoke(output):
    rows = {"sft": [], "opd": [], "dev": []}
    for name in rows:
        for i, (value, status) in enumerate(((3.2, "low"), (4.1, "normal"), (5.5, "high"), (3.9, "normal"))):
            key = f"synthetic-{name}-{i}"
            for phase in ("initial", "reassessment"):
                observation = {"evidence": [{"kind": "potassium", "value": value, "unit": "mEq/L"}]}
                row = example(messages(observation, phase, []), key, phase, status, [])
                answer = json.dumps(dict(diagnosis=status, plan="observe", orders=[], text="Review the synthetic value."))
                if name == "sft":
                    row = dict(messages=[*row["prompt"], dict(role="assistant", content=answer)],
                               enable_thinking=False, extra_info=row["extra_info"])
                rows[name].append(row)
    publish(output, rows, dict(dataset=SOURCE, scope="synthetic_smoke", patients=dict.fromkeys(rows, 4)))


def evaluate(args):
    import pyarrow.parquet as pq

    manifest = read(args.data / "manifest.json")
    panel = getattr(args, "panel", "dev")
    path = args.data / f"{panel}.parquet"
    if sha(path) != manifest["sha256"][path.name] or args.output.exists():
        raise ValueError("Use a verified evaluation snapshot and a fresh output file")
    if urlparse(args.endpoint).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Evaluation accepts a loopback model endpoint only")
    rows = pq.read_table(path).to_pylist()

    def infer(row):
        target = ground_truth(row["reward_model"]["ground_truth"])
        body = dict(
            model=args.model, messages=row["prompt"], temperature=0, max_tokens=args.max_tokens,
            chat_template_kwargs={"enable_thinking": False})
        if args.decoding == "constrained":
            body["structured_outputs"] = {"json": decision_schema(target["optional_orders"], target.get("plans", PLANS))}
        request = Request(args.endpoint, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with OPENER.open(request, timeout=180) as response:
            result = json.load(response)
        if result["model"] != (args.returned_model or args.model):
            raise ValueError("Evaluation model identity differs")
        choice = result["choices"][0]
        text = choice["message"]["content"] or ""
        return dict(**row["extra_info"], **assess_reply(text, target), expected=target["status"],
                    finish=choice["finish_reason"])

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        predictions = list(executor.map(infer, rows))
    episodes = {}
    for row in predictions:
        phases = episodes.setdefault(row["case"], {})
        if row["phase"] in phases:
            raise ValueError("Duplicate phase in Dev manifest")
        phases[row["phase"]] = row
    phase_set = set(manifest.get("phases", ("initial", "reassessment")))
    if any(set(phases) != phase_set for phases in episodes.values()):
        raise ValueError("Dev pairs are incomplete")
    summary = dict(model=args.model, returned_model=args.returned_model or args.model,
                   scope=manifest["scope"], panel=panel, max_tokens=args.max_tokens, decoding=args.decoding,
                   thinking=False, patients=len(episodes),
                   decisions=len(predictions), valid=sum(r["valid"] for r in predictions),
                   strict_json=sum(r["strict_json"] for r in predictions),
                   diagnosis_correct=sum(r["diagnosis_correct"] for r in predictions),
                   correct=sum(r["correct"] for r in predictions),
                   both_correct=sum(all(r["correct"] for r in pair.values()) for pair in episodes.values()),
                   both_diagnoses_correct=sum(all(r["diagnosis_correct"] for r in pair.values()) for pair in episodes.values()),
                   finish=dict(Counter(r["finish"] for r in predictions)))
    summary[f"{panel}_sha256"] = sha(path)
    if phase_set == {"initial", "reassessment"}:
        summary.update(changed_label_patients=sum(p["initial"]["expected"] != p["reassessment"]["expected"]
                                                  for p in episodes.values()),
                       false_status_change=sum(p["initial"]["expected"] == p["reassessment"]["expected"]
                                               and all(r["valid"] for r in p.values())
                                               and p["initial"]["diagnosis"] != p["reassessment"]["diagnosis"]
                                               for p in episodes.values()))
    if predictions and "order_correct" in predictions[0]:
        summary["orders_correct"] = sum(r["order_correct"] for r in predictions)
        summary["by_order_change"] = {}
        for label, changed in (("changed", True), ("unchanged", False)):
            group = [r for r in predictions if bool(r["expected_actions"]) == changed]
            summary["by_order_change"][label] = dict(n=len(group),
                orders_correct=sum(r["order_correct"] for r in group), joint_correct=sum(r["correct"] for r in group))
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "evaluation.json"
        staged.write_text(json.dumps(dict(summary=summary, rows=predictions), indent=2) + "\n")
        staged.replace(args.output)
    print(json.dumps(summary, indent=2), flush=True)


def compare(files):
    runs = [read(path) for path in files]
    shared = ("scope", "max_tokens", "thinking", "decoding")
    contracts = set()
    for run in runs:
        summary = run["summary"]
        panel = summary.get("panel", "dev")
        contracts.add((panel, summary[f"{panel}_sha256"], *(summary[name] for name in shared)))
    if len(contracts) != 1:
        raise ValueError("Checkpoints must share the evaluation snapshot and decoding budget")
    indexed = [{row["index"]: row for row in run["rows"]} for run in runs]
    first = indexed[0]
    if any(not rows or len(rows) != len(run["rows"]) or rows.keys() != first.keys()
           or any(rows[key].get(field) != first[key].get(field) for key in first
                  for field in ("case", "phase", "expected", "expected_actions"))
           for run, rows in zip(runs, indexed)):
        raise ValueError("Checkpoints have different paired decisions")
    comparisons = []
    for result, rows in zip(runs[1:], indexed[1:]):
        pairs = [(first[key], rows[key]) for key in first]
        outcomes = {}
        metrics = ("diagnosis_correct", "correct", "strict_json")
        if "order_correct" in pairs[0][0]:
            metrics += ("order_correct", "plan_correct")
        for metric in metrics:
            counts = Counter((before[metric], after[metric]) for before, after in pairs)
            outcomes[metric] = dict(gained=counts[False, True], lost=counts[True, False],
                                    both=counts[True, True], neither=counts[False, False])
        labeled = [(before, after) for before, after in pairs
                   if before["diagnosis"] is not None and after["diagnosis"] is not None]
        same_label = [(before, after) for before, after in pairs if before["diagnosis"] == after["diagnosis"]]
        attribution = dict(
            both_have_label=len(labeled),
            gained_correct_label=sum(not before["diagnosis_correct"] and after["diagnosis_correct"] for before, after in labeled),
            lost_correct_label=sum(before["diagnosis_correct"] and not after["diagnosis_correct"] for before, after in labeled),
            newly_emitted_correct_label=sum(before["diagnosis"] is None and after["diagnosis_correct"] for before, after in pairs),
            ceased_emitting_correct_label=sum(before["diagnosis_correct"] and after["diagnosis"] is None for before, after in pairs),
            correct_gained_same_label=sum(not before["correct"] and after["correct"] for before, after in same_label),
            strict_json_gained_same_label=sum(not before["strict_json"] and after["strict_json"] for before, after in same_label),
        )
        comparisons.append(dict(reference=runs[0]["summary"]["model"], model=result["summary"]["model"],
                                decisions=len(first), outcomes=outcomes, attribution=attribution))
    print(json.dumps(comparisons, indent=2))


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="stage", required=True)
    collect = subs.add_parser("prepare")
    for field in ("data-dir", "collection", "proposals", "dev-traces", "output"):
        collect.add_argument(f"--{field}", type=Path, required=True)
    collect.add_argument("--env", default="http://127.0.0.1:18769")
    collect.add_argument("--sft-pairs", type=int, default=16)
    collect.add_argument("--jobs", type=int, default=4)
    fixture = subs.add_parser("smoke")
    fixture.add_argument("--output", type=Path, required=True)
    contract = subs.add_parser("add-output-contract")
    contract.add_argument("--data", type=Path, required=True)
    contract.add_argument("--output", type=Path, required=True)
    score = subs.add_parser("eval")
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--endpoint", required=True)
    score.add_argument("--model", required=True)
    score.add_argument("--returned-model", help="Verified canonical service ID for a known alias")
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--panel", choices=("dev", "test"), default="dev")
    score.add_argument("--jobs", type=int, default=4)
    score.add_argument("--max-tokens", type=int, default=512)
    score.add_argument("--decoding", choices=("free", "constrained"), default="free")
    paired = subs.add_parser("compare")
    paired.add_argument("files", nargs="+", type=Path)
    args = p.parse_args()
    if args.stage == "prepare":
        prepare(args)
    elif args.stage == "smoke":
        smoke(args.output)
    elif args.stage == "add-output-contract":
        add_output_contract(args.data, args.output)
    elif args.stage == "eval":
        evaluate(args)
    else:
        if len(args.files) < 2:
            p.error("compare needs two or more checkpoint evaluations")
        compare(args.files)


if __name__ == "__main__":
    main()
