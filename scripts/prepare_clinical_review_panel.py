"""Build a blinded, patient-distinct clinical review packet on the authorized data host."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import tempfile


VERSION = "clinical-order-review-v1"
KCL = "potassium_chloride"
LABELS = {"add_potassium_chloride": "add", "change_potassium_chloride": "revise",
          "stop_potassium_chloride": "cancel"}
FAMILIES = ("initial_assessment", "orders_and_reassessment", "inpatient_reassessment",
            "medication_and_monitoring", "disposition_and_handoff", "discharge_and_followup")


def load(path):
    return json.loads(path.read_text())


def save(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, ensure_ascii=False, separators=(",", ":"))
        stream.write("\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def connect(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


def relative(event, cut):
    minutes = (datetime.fromisoformat(event) - datetime.fromisoformat(cut)).total_seconds() / 60
    return f"T{minutes:+.1f} 分钟"


def field(items, label, value, prefix):
    items.append({"id": f"{prefix}{len(items)+1}", "label": label, "value": value})


def read_rosters(private, training, icustays):
    root = private / "decision-full-v1"
    index = {r["key"]: r for r in map(json.loads, (root/"screening.jsonl").read_text().splitlines())}
    decision = {r["case_key"]: r for r in load(root/"cases.json")}
    cohort = load(training/"revision-preference-v2/packets/cohort.private.json")
    forbidden = set(cohort["patients"].values())
    previous = set(load(root/"collection-v1/collection.json")["cases"])
    previous.update(c["case_key"] for c in load(private/"decision-v1/cases.json"))
    for pairs in load(training/"hard-decision-v1/data/selection.private.json").values():
        previous.update(key for pair in pairs for key in pair)
    forbidden.update(index[key]["patient"] for key in previous if key in index)
    long_stays = {r["case_id"] for r in load(private/"long-horizon-icu-v1/cases.json")}
    # Link every old ICU encounter to a patient before excluding it. A patient
    # can occur in another ICU stay under the same or a separate admission.
    with icustays.open() as stream:
        matched = set()
        for row in csv.DictReader(stream):
            identifier = "lh_icu_" + hashlib.sha256(str(int(row["stay_id"])).encode()).hexdigest()[:12]
            if identifier in long_stays:
                matched.add(identifier)
                forbidden.add(hashlib.sha256(f"mimic|{int(row['subject_id'])}".encode()).hexdigest())
        if matched != long_stays:
            raise ValueError("An earlier long-ICU encounter could not be linked to its patient.")
    pool = private/"patient-task-pool-v1.sqlite"
    with connect(pool) as db:
        enrolled = set()
        for person, locator, partition in db.execute(
                "SELECT patient,locator,partition FROM episodes WHERE task='mimic.icu.recheck'"):
            stay = int(json.loads(locator)[0])
            if partition == "legacy_eval":
                enrolled.add((person,stay))
    return index, decision, forbidden, enrolled


def window_label(window):
    actions = window["actions"]
    if not actions:
        return "no_recorded_change"
    if len({a.get("action") for a in actions}) == 1:
        return LABELS.get(actions[0].get("action"))
    return None


def raw_evidence(raw, targets):
    """Query exact patient/admission orders. Future transactions stay in the private key."""
    with connect(raw) as db:
        db.execute("CREATE TEMP TABLE panel(pid,hadm,cut,release,due,PRIMARY KEY(pid,hadm))")
        db.executemany("INSERT INTO panel VALUES (?,?,?,?,?)", targets)
        db.execute("""CREATE TEMP TABLE meds AS
          SELECT p.subject_id AS pid,p.hadm_id AS hadm,p.poe_id AS oid,p.pharmacy_id AS rx,
                 p.medication AS drug,p.starttime AS start,p.stoptime AS stop,p.entertime AS entered,
                 p.verifiedtime AS verified,p.route AS route,p.frequency AS freq
          FROM pharmacy p CROSS JOIN panel t ON p.subject_id=t.pid AND p.hadm_id=t.hadm
          WHERE p.poe_id IS NOT NULL AND (lower(trim(p.medication)) LIKE 'potassium chloride%'
             OR lower(trim(p.medication)) LIKE 'kcl%')""")
        meds = defaultdict(list)
        db.row_factory = sqlite3.Row
        for row in db.execute("SELECT * FROM meds"):
            meds[row["pid"],row["hadm"]].append(dict(row))
        orders = defaultdict(list)
        for row in db.execute("""SELECT p.subject_id,p.hadm_id,p.poe_id AS id,p.ordertime AS time,
                      p.transaction_type AS op,p.discontinue_of_poe_id AS ref
              FROM poe p CROSS JOIN panel t ON p.subject_id=t.pid AND p.hadm_id=t.hadm
              WHERE p.order_type='Medications' AND p.ordertime<t.due ORDER BY p.ordertime,p.poe_seq"""):
            orders[row["subject_id"],row["hadm_id"]].append(dict(row))
        # eMAR detail has no independent posting time. Use the timestamped parent event only.
        administrations = defaultdict(list)
        for row in db.execute("""SELECT e.subject_id,e.hadm_id,e.charttime,e.storetime,e.medication,e.event_txt
              FROM emar e CROSS JOIN panel t ON e.subject_id=t.pid AND e.hadm_id=t.hadm
              WHERE e.charttime>=datetime(t.cut,'-24 hours') AND e.charttime<=e.storetime
                AND e.storetime<t.release AND (lower(e.medication) LIKE '%potassium chloride%'
                 OR lower(e.medication) LIKE 'kcl%' OR lower(e.medication) LIKE '%furosemide%'
                 OR lower(e.medication) LIKE '%bumetanide%' OR lower(e.medication) LIKE '%torsemide%')
              ORDER BY e.storetime,e.charttime,e.emar_seq"""):
            administrations[row["subject_id"],row["hadm_id"]].append(dict(row))
        return meds, orders, administrations


def project(case, screen, window, meds, orders, administrations):
    cut, release = case["cut"], window["release"]
    first = screen["first"]
    baseline = case["index_k"]
    if not (baseline["charttime"] <= baseline["storetime"] <= cut < first["charttime"]
            <= first["storetime"] == release <= case["end"]):
        return None, "ambiguous_lab_clock"
    if first["valuenum"] != window["post"] or first["valueuom"].lower() not in ("meq/l","mmol/l"):
        return None, "unverified_report"
    # Past transactions remove outdated orders. A retrospective stop time, if present,
    # is used solely to verify activity. It is never displayed as a planned future stop.
    past = [r for r in orders if r["time"] < release]
    drug_orders = {m["oid"] for m in meds}
    if any(cut < o["time"] < release and (o["id"] in drug_orders or o["ref"] in drug_orders)
           for o in past):
        return None, "regimen_changed_before_report"
    if any(cut < t < release for m in meds for t in (m["verified"],m["start"],m["stop"]) if t):
        return None, "regimen_changed_before_report"
    active = {r["id"] for r in past if r["time"] <= cut and r["op"] in ("New","Change")}
    active -= {r["ref"] for r in past if r["op"] in ("D/C","Change")}
    regimens = [m for m in meds if m["oid"] in active and m["entered"] and m["entered"] <= cut
                and m["verified"] and m["verified"] <= cut and m["start"] and m["start"] <= cut
                and (not m["stop"] or m["stop"] > release) and m["freq"] and m["route"]]
    regimens = [r for r in regimens if not re.search(r'\bonce\b|stat|^1\s*x|one.?time|^1$',r["freq"],re.I)]
    if not regimens:
        return None, "no_verified_continuing_regimen_at_both_points"
    # When classifying a revision/cancellation, require that it targets an order
    # presented in the initial plan. Separate new orders must join to KCl by POE ID.
    for a in window["actions"]:
        if not any((o["id"],o["op"],o["ref"],o["time"]) ==
                   (a["id"],a["trans"],a["previous"],a["when"]) for o in orders):
            return None, "unverified_subsequent_transaction"
        if a["action"].startswith(("change_","stop_")) and a["previous"] not in {m["oid"] for m in regimens}:
            return None, "revision_of_different_regimen"
        if a["action"].startswith("add_") and a["id"] not in {m["oid"] for m in meds}:
            return None, "unverified_new_drug"
    before, masked, report = [], [], []
    field(before,"评审任务","评估当前补钾医嘱和监测安排。允许多个合理选项，证据不足时请说明所缺信息。T+0 为记录初评截点。","B")
    field(before,"既有计划来源","同次住院、初评前已录入并核实的药房补钾医嘱；未提供医生对用药目的的文字论证。处方剂量未独立核验。","B")
    unique = sorted(set((m["entered"],m["verified"],m["start"],m["drug"],m["freq"],m["route"]) for m in regimens))
    for entered,verified,start,drug,freq,route in unique:
        field(before,"初评时在用医嘱",f"{drug}；途径 {route}；频次 {freq}；录入 {relative(entered,cut)}；已核实 {relative(verified,cut)}；开始 {relative(start,cut)}。","B")
    names = {"potassium":"血钾","creatinine":"肌酐","glucose":"葡萄糖"}
    labs = sorted({(v["storetime"],v["charttime"],v["test"],v["valuenum"],v["valueuom"])
                   for v in [baseline]+case["labs"] if v["test"] in names
                   and v["charttime"]<=v["storetime"]<release})
    for stored,collected,test,val,unit in labs:
        items, prefix = (before,"B") if stored<=cut else (masked,"M")
        field(items,names[test],f"{val:g} {unit}；采样 {relative(collected,cut)}；发布 {relative(stored,cut)}。",prefix)
    for row in administrations:
        items,prefix=(before,"B") if row["storetime"]<=cut else (masked,"M")
        field(items,"已写入的给药事件",f"{row['medication']}；{row['event_txt']}；记录时间 {relative(row['charttime'],cut)}；写入 {relative(row['storetime'],cut)}。",prefix)
    field(before,"证据范围","仅呈现所列医嘱、已发布检验和已写入的部分相关给药事件。缺少记录不能用来认定未给药。","B")
    field(masked,"复评时点",f"{relative(release,cut)}。","M")
    field(report,"新发布的血钾",f"{first['valuenum']:g} {first['valueuom']}；采样 {relative(first['charttime'],cut)}；发布 {relative(release,cut)}。","R")
    return dict(before=before,masked=masked,report=report), None


def prepare(private, training, raw, icustays, output, limit):
    if limit<1 or output.exists():
        raise ValueError("Use a positive batch size and a new output directory.")
    index,cases,excluded,registered=read_rosters(private,training,icustays)
    windows_path=training/"hard-decision-v1/order-window-4h.private.json"
    windows=load(windows_path)
    cohort=Counter()
    pending=[]
    with connect(private/"hosp-k-v1.sqlite") as db:
        visits={stay:(pid,hadm) for stay,pid,hadm in db.execute("SELECT stay,pid,hadm FROM matched")}
    for w in windows:
        if w["split"]!="legacy_eval":
            continue
        key=w["case"]; s=index[key]; c=cases[key]; stay=int(s["stay"])
        if s["patient"]!=w["patient"] or c["partition"]!=s["partition"] or (s["patient"],stay) not in registered:
            raise ValueError("Patient, encounter, or partition mismatch.")
        if KCL not in w["preactive"]:
            continue
        cohort["order_leads_before_release"]+=1
        if s["patient"] in excluded:
            cohort["known_prior_special_panel"]+=1
            continue
        if window_label(w) is None:
            cohort["other_or_mixed_recorded_transactions"]+=1
            continue
        pending.append((w,s,c,visits[stay]))
    targets=[(*visit,c["cut"],w["release"],w["window_end"]) for w,s,c,visit in pending]
    meds,orders,admins=raw_evidence(raw,targets)
    possible=[]
    for w,s,c,visit in pending:
        packet,reason=project(c,s,w,meds[visit],orders[visit],admins[visit])
        if reason:
            cohort[reason]+=1
        else:
            possible.append((w,packet))
    if len({w["patient"] for w,p in possible})!=len(possible):
        raise ValueError("Duplicate patient in candidate corpus")
    by_label=defaultdict(list)
    for w,p in possible:
        by_label[window_label(w)].append((w,p))
    for group in by_label.values():
        group.sort(key=lambda entry:hashlib.sha256((VERSION+entry[0]["case"]).encode()).hexdigest())
    # Round robin oversamples scarce historical action types, independent of model output.
    ordered=[]
    for i in range(max(map(len,by_label.values()),default=0)):
        for label in ("cancel","revise","add","no_recorded_change"):
            if i<len(by_label[label]): ordered.append(by_label[label][i])
    if not ordered:
        raise ValueError("No verified patient with continuing prior regimen.")
    selected=ordered[:limit]
    tokens={w["case"]:secrets.token_hex(10) for w,_ in ordered}
    packets=[dict(case_id=tokens[w["case"]],**p) for w,p in selected]
    packets.sort(key=lambda p:p["case_id"])  # ordering must not disclose strata
    outcome_key=[dict(case_id=tokens[w["case"]],source_case=w["case"],source_patient=w["patient"],
                      split=w["split"],observed_transaction=window_label(w),observation_end=w["window_end"],
                      selected=i<len(selected),position_in_stratified_reserve=i,
                      plan_source="prior_verified_pharmacy_order",primary_family="medication_and_monitoring")
                 for i,(w,_) in enumerate(ordered)]
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage=Path(tmp)/"result"; stage.mkdir(mode=0o700)
        save(stage/"panel.json",dict(version="doctor-review-v1",cases=packets))
        save(stage/"mapping.private.json",outcome_key)
        save(stage/"reserve.private.json",dict(version="doctor-review-v1",cases=[
            dict(case_id=tokens[w["case"]],**p) for w,p in ordered[limit:]]))
        n=len(packets)
        receipt=dict(version=VERSION,registered_stage="legacy_eval",pool=cohort,
            eligibility="A scheduled KCl pharmacy/POE order entered, verified and started by the initial cutoff with no recorded stop before report. One-time and stat frequencies excluded. Subset based on usable clinical inputs and historical stratum.",
            existing_plan_source="Pre-existing verified medication order; clinician-authored justification not assessed.",
            eligible_by_history={k:len(v) for k,v in by_label.items()},independent_patients=n,reserve=len(ordered)-n,
            selected_by_history=Counter(window_label(w) for w,p in selected),
            verified_old_plan_families={f:(n if f=="medication_and_monitoring" else 0) for f in FAMILIES},
            families_scope="Counts are for this constructed review service only; other families lack verified task-specific old plans/endpoints here.",
            exposure="All cases derive from previously evaluated 228-patient fixed biochemistry Legacy Eval. Prior case exposure is known. Known long-ICU patients, hard-order rosters, frozen teacher/training cohort and archived collection/pilot case keys are excluded. This is a new review of previous patients, not an unseen Test.",
            timestamp_semantics="Before through frozen initial cutoff; additional history strictly before report; release includes the new laboratory result. Source eMAR events show observed and chart-posting clocks separately. Pharmacy route/frequency use the verified order record; no future stop time displayed.",
            history_semantics="No recorded change describes only the bounded observed source window, not clinical necessity. Enriched primary batch; prior plan and case history are observational.",
            outcomes_assigned_by_clinician=0,inputs={str(f.name):digest(f) for f in
             [windows_path,private/"decision-full-v1/screening.jsonl",private/"decision-full-v1/cases.json",private/"patient-task-pool-v1.sqlite",icustays]},
            packet_sha256=digest(stage/"panel.json"),mapping_sha256=digest(stage/"mapping.private.json"))
        save(stage/"receipt.json",receipt)
        stage.rename(output)
    print(json.dumps(receipt,ensure_ascii=False),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("private","training","raw","icustays","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--limit",type=int,default=16)
    a=parser.parse_args()
    prepare(a.private,a.training,a.raw,a.icustays,a.output,a.limit)
