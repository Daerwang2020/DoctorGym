"""Audit recorded KCl revisions and freeze matched Train-only replay cases."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import consult_replay_reward as replay
from export_consult_med_admin import category
import multitask_posttrain as train

REVISIONS = {"change_potassium_chloride", "stop_potassium_chloride"}


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)


def eligible_new(window):
    return window["p"] == window["q"] and set(window["seen"]) in ({kind} for kind in REVISIONS)


def active_at_release(window):
    active = {}
    for row in sorted(window["prior"], key=lambda r: (r["when"], r["id"])):
        if row["when"] >= window["release"]:
            raise ValueError("An old order is dated after the report")
        if row["trans"] in ("D/C", "Change"):
            active.pop(row["previous"], None)
        if row["trans"] in ("New", "Change") and row["category"] == replay.DRUG:
            active[row["id"]] = row
    return active


def audit_raw(candidates, index, raw, linked):
    with sqlite3.connect(linked.resolve().as_uri() + "?mode=ro", uri=True) as db:
        admissions = dict((stay, (pid, hadm)) for stay, pid, hadm in db.execute("SELECT stay,pid,hadm FROM matched"))
    expected = {}
    for key, window in candidates.items():
        if len(window["actions"]) != 1:
            continue
        action = window["actions"][0]
        prior = active_at_release(window).get(action["previous"])
        if (prior is None or action["category"] != replay.DRUG or action["action"] not in REVISIONS
                or action["trans"] not in ("Change", "D/C")
                or not prior["when"] < window["release"] < action["when"] < window["window_end"]):
            continue
        expected[key] = (admissions[int(index[key]["stay"])], prior, action)
    requests = {(pid, visit, row["id"]) for (pid, visit), prior, action in expected.values() for row in (prior, action)}
    with sqlite3.connect(raw.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        db.execute("CREATE TEMP TABLE requested(pid,visit,id,PRIMARY KEY(pid,visit,id))")
        db.executemany("INSERT INTO requested VALUES (?,?,?)", requests)
        found = set(db.execute("""
            SELECT p.subject_id,p.hadm_id,p.poe_id,p.ordertime,p.transaction_type,p.discontinue_of_poe_id
            FROM poe p CROSS JOIN requested t
            ON p.subject_id=t.pid AND p.hadm_id=t.visit AND p.poe_id=t.id
        """))
        pharmacy = defaultdict(set)
        for pid, visit, ident, drug in db.execute("""
            SELECT p.subject_id,p.hadm_id,p.poe_id,p.medication
            FROM pharmacy p CROSS JOIN requested t
            ON p.subject_id=t.pid AND p.hadm_id=t.visit AND p.poe_id=t.id
        """):
            pharmacy[pid, visit, ident].add((drug or "").strip().lower())
    passed = set()
    for key, ((pid, visit), prior, action) in expected.items():
        if not all((pid, visit, row["id"], row["when"], row["trans"], row["previous"]) in found
                   for row in (prior, action)):
            continue
        if not any(name.startswith(("potassium chloride", "kcl")) for name in pharmacy[pid, visit, prior["id"]]):
            continue
        passed.add(key)
    return passed


def materialize(window, case, record, label):
    if case["partition"] != "train" or record["partition"] != "train" or record["patient"] != window["patient"]:
        raise ValueError("Unexpected patient assignment")
    first = record["first"]
    if (first["storetime"] != window["release"] or not case["cut"] < first["charttime"] <= first["storetime"] <= case["end"]
            or case["index_k"]["storetime"] > case["cut"]
            or case["decision"]["status_before"] != window["p"] or case["decision"]["status_after"] != window["q"]):
        raise ValueError("The timeline disagrees with the chart source")
    if not any(row["test"] == "potassium" and row["storetime"] == first["storetime"]
               and row["valuenum"] == first["valuenum"] for row in case["labs"]):
        raise ValueError("The frozen result is absent")
    active = active_at_release(window)
    if bool(active) != (replay.DRUG in window["preactive"]):
        raise ValueError("Active order reconstruction disagrees with the source")
    result = dict(release=window["release"], expected_operations=[] if label == "maintain" else [label],
                  prior_active=bool(active))
    if active:
        activation = min(row["when"] for row in active.values())
        if activation > case["cut"]:
            result["prior_activated_at"] = activation
    return dict(case, replay=result)


def replay_passes(case, window):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        case_path, chart_path = root / "case.json", root / "chart.json"
        key = case["case_key"]
        save(case_path, [case])
        save(chart_path, {key: [dict(recorded_at=row["when"], medication=row["category"], status=row["trans"])
                                for row in sorted(window["prior"], key=lambda r: r["when"])]})
        env = replay.ReplayConsult(case_path, root/"ledger.sqlite", result_handoff=True, workflow_context=chart_path)
        list(train.grades(env, case))


def feature(window, case):
    before = float(case["index_k"]["valuenum"])
    return dict(repeat=float(window["post"]), trend=float(window["post"])-before,
                elapsed=(datetime.fromisoformat(window["release"])-datetime.fromisoformat(case["cut"])).total_seconds()/60,
                active=replay.DRUG in window["preactive"], direction=(window["p"], window["q"]))


def administration_coverage(windows, raw, linked):
    with sqlite3.connect(linked.resolve().as_uri() + "?mode=ro", uri=True) as db:
        admissions = {stay:(pid,visit) for stay,pid,visit in db.execute("SELECT stay,pid,hadm FROM matched")}
    targets=[]
    for key,row in windows.items():
        pid,visit=admissions[int(row["stay"])]
        end=datetime.fromisoformat(row["release"])
        targets.append((pid,visit,key,(end-timedelta(hours=24)).isoformat(" "),row["release"]))
    with sqlite3.connect(raw.resolve().as_uri()+"?mode=ro&immutable=1", uri=True) as db:
        db.execute("CREATE TEMP TABLE target(pid,visit,id,start,end,PRIMARY KEY(pid,visit,id))")
        db.executemany("INSERT INTO target VALUES (?,?,?,?,?)",targets)
        db.create_function("med_category",1,lambda name:category(name or ""),deterministic=True)
        return {v[0] for v in db.execute("""
            SELECT DISTINCT t.id FROM emar e CROSS JOIN target t
            ON e.subject_id=t.pid AND e.hadm_id=t.visit
            WHERE e.charttime>=t.start AND e.charttime<=e.storetime AND e.storetime<t.end
              AND med_category(e.medication) IS NOT NULL
        """)}


def distance(a, b, same_admin):
    repeat=abs(a["repeat"]-b["repeat"])
    trend=abs(a["trend"]-b["trend"])
    return (a["active"]!=b["active"],a["direction"]!=b["direction"],repeat>0.2 or trend>0.4,
            not same_admin,repeat+0.5*trend+0.001*abs(a["elapsed"]-b["elapsed"]))


def prepare(source, windows, private, raw, icustays, output):
    output.mkdir(mode=0o700, exist_ok=False)
    event = {r["case"]:r for r in load(windows) if r["split"]=="train"}
    with (private/"decision-full-v1/screening.jsonl").open() as stream:
        index = {r["key"]:r for r in map(json.loads, stream) if r["partition"]=="train"}
    cases = {r["case_key"]:r for r in load(private/"decision-full-v1/cases.json") if r["partition"]=="train"}
    old_train = load(source/"train-cases.private.json")
    old_manifest = load(source/"manifest.json")
    if any(train.workflow.file_hash(source/name) != sha for name, sha in old_manifest["sha256"].items()):
        raise ValueError("Original input changed")
    protected = {r["patient"] for r in train.pq.read_table(source/"dev.parquet",columns=["patient"]).to_pylist()}
    protected.update(patient for case,patient in train.workflow.icu_cohort(private,icustays)
                     if case["split"] in ("dev","test"))
    warm_patients = {r["patient"] for r in train.pq.read_table(source/"sft.parquet",columns=["patient"]).to_pylist()}
    candidate = {key:w for key,w in event.items() if eligible_new(w)}
    if len(candidate)!=13:
        raise ValueError(f"Expected 13 proposed revisions, found {len(candidate)}")
    print("Checking exact old and new POE records for 13 putative revisions", flush=True)
    raw_pass = audit_raw(candidate,index,raw,private/"hosp-k-v1.sqlite")
    decisions, audits = {}, {}
    for key,w in candidate.items():
        if key not in raw_pass:
            audits[key]="raw_transaction_or_active_predecessor_unverified"
            continue
        try:
            c = materialize(w,cases[key],index[key],"revise_potassium_chloride")
            replay_passes(c,w)
        except (ValueError,replay.RuntimeFault) as error:
            audits[key]="replay: "+str(error)
        else:
            audits[key]="verified"
            decisions[key]=c
    verified_new = set(decisions)
    print("New candidate audit:", dict(Counter(audits.values())),flush=True)
    excluded_new={key for key in verified_new if index[key]["patient"] in protected}
    for key in excluded_new:
        del decisions[key]
    for case in old_train:
        if case["replay"]["expected_operations"]:
            key=case["case_key"]
            decisions[key]=materialize(event[key],cases[key],index[key],case["replay"]["expected_operations"][0])
    if protected & {index[key]["patient"] for key in decisions}:
        raise ValueError("A positive patient overlaps frozen Dev")
    used = {index[key]["patient"] for key in decisions}
    stable = [(key,feature(w,cases[key])) for key,w in event.items()
              if not w["seen"] and key in cases and index[key]["patient"] not in protected|used]
    admin=administration_coverage({key:event[key] for key in {*decisions,*(k for k,_ in stable)}},
                                 raw,private/"hosp-k-v1.sqlite")
    pairs=[]
    for key in sorted(decisions,key=lambda k:(k not in verified_new,k)):
        reference=feature(event[key],decisions[key])
        for control,facts in sorted(stable,key=lambda e:distance(reference,e[1],(key in admin)==(e[0] in admin))):
            patient=index[control]["patient"]
            if patient in used:
                continue
            try:
                c=materialize(event[control],cases[control],index[control],"maintain")
                replay_passes(c,event[control])
            except (ValueError,replay.RuntimeFault):
                continue
            decisions[control]=c
            used.add(patient)
            pairs.append(dict(positive=key,control=control,expected=train.order_reference(decisions[key]),
                              same_order_status=reference["active"]==facts["active"],
                              same_status_transition=reference["direction"]==facts["direction"],
                              same_administration_coverage=(key in admin)==(control in admin),
                              repeat_difference=round(abs(reference["repeat"]-facts["repeat"]),3),
                              trend_difference=round(abs(reference["trend"]-facts["trend"]),3),
                              both_new=index[key]["patient"] not in warm_patients and patient not in warm_patients))
            break
        else:
            raise ValueError("A positive case did not have a replayable control")

    # Reserve matched pairs entirely within the original Train partition for teacher screening.
    gate=[]
    for label,n in (("revise_potassium_chloride",3),("add_potassium_chloride",3)):
        opts=sorted((pair for pair in pairs if pair["expected"]==label),
                    key=lambda pair:(not pair["both_new"],pair["positive"] not in verified_new,pair["positive"]))
        gate.extend(opts[:n])
    if len(gate)!=6:
        raise ValueError("Teacher qualification needs both change types")
    held={pair[field] for pair in gate for field in ("positive","control")}
    train_keys=set(decisions)-held
    src=output/"cohort"
    src.mkdir()
    digests={}
    for name, rows in (("train-cases.private.json",[c for _,c in sorted(decisions.items())]),
                       ("dev-cases.private.json",load(source/"dev-cases.private.json"))):
        save(src/name,rows)
        digests[name]=train.workflow.file_hash(src/name)
    save(src/"manifest.json",dict(sha256={"dev.parquet":old_manifest["sha256"]["dev.parquet"],**digests}))
    replay.export_workflow_context(src/"train-cases.private.json",windows,src/"train-chart.private.json")
    private_summary=dict(revision_candidates=audits, pairs=pairs, teacher_keys=sorted(held),sft_keys=sorted(train_keys),
                         patients={key:index[key]["patient"] for key in decisions})
    save(output/"cohort.private.json",private_summary)
    summary=dict(new_candidates=13,new_verified=len(raw_pass & verified_new),
                 verified_revisions_excluded_cross_panel=len(excluded_new),
                 rejection_reasons=Counter(v for v in audits.values() if v!="verified"),
                 matched_pairs=len(pairs),same_order_status=sum(p["same_order_status"] for p in pairs),
                 same_status_transition=sum(p["same_status_transition"] for p in pairs),
                 same_administration_coverage=sum(p["same_administration_coverage"] for p in pairs),
                 repeat_within_02=sum(p["repeat_difference"]<=0.2 for p in pairs),
                 trend_within_04=sum(p["trend_difference"]<=0.4 for p in pairs),
                 gate_pairs=len(gate),gate_pairs_new_to_warm=sum(p["both_new"] for p in gate),
                 train_rows=Counter(train.order_reference(decisions[k]) for k in train_keys))
    save(output/"cohort-receipt.json",summary)
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","windows","private","raw","icustays","output"):
        p.add_argument(f"--{key}",type=Path,required=True)
    args=p.parse_args()
    prepare(**vars(args))
