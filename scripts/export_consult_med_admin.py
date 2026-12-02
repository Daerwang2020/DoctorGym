"""Project same-admission eMAR evidence released before the frozen consult decision."""

import argparse
from collections import defaultdict
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def category(name):
    if re.search(r"potassium chloride|\bkcl\b|\bk-dur\b|\bklor-con\b", name, re.IGNORECASE):
        return "potassium_chloride"
    if re.search(r"furosemide|lasix|bumetanide|bumex|torsemide", name, re.IGNORECASE):
        return "loop_diuretic"
    return None


def export(data, private, raw, output):
    manifest = json.loads((data / "manifest.json").read_text())
    index = {}
    with (private / "decision-full-v1/screening.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            index[row["key"]] = row
    with sqlite3.connect((private / "hosp-k-v1.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as hosp:
        visits = {stay: (pid, hadm) for stay, pid, hadm in hosp.execute("SELECT stay,pid,hadm FROM matched")}

    targets, panels, patients = [], {}, set()
    for split, partition in (("train", "train"), ("dev", "development")):
        filename = f"{split}-cases.private.json"
        if digest(data / filename) != manifest["sha256"][filename]:
            raise ValueError("Frozen cohort changed")
        rows = json.loads((data / filename).read_text())
        panels[split] = {case["case_key"]: [] for case in rows}
        for case in rows:
            key = case["case_key"]
            record = index[key]
            if record["partition"] != partition or case["partition"] != partition or record["patient"] in patients:
                raise ValueError("Unexpected patient assignment")
            patients.add(record["patient"])
            pid, hadm = visits[int(record["stay"])]
            end = datetime.fromisoformat(case["replay"]["release"])
            targets.append((pid, hadm, split, key, (end - timedelta(hours=24)).isoformat(" "), end.isoformat(" ")))
    with sqlite3.connect(raw.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        db.execute("CREATE TEMP TABLE targets(pid,hadm,split,case_key,earliest,cutoff,PRIMARY KEY(pid,hadm))")
        db.executemany("INSERT INTO targets VALUES (?,?,?,?,?,?)", targets)
        db.create_function("med_category", 1, lambda name: category(name or ""), deterministic=True)
        # A single raw-table scan with lookups into the small keyed target set.
        db.execute("""
            CREATE TEMP TABLE matched AS
            SELECT t.split,t.case_key,t.cutoff,e.subject_id,e.emar_id,e.emar_seq,
                   e.charttime,e.storetime,med_category(e.medication) AS drug,e.event_txt
            FROM emar e CROSS JOIN targets t
            ON e.subject_id=t.pid AND e.hadm_id=t.hadm
            WHERE e.charttime>=t.earliest AND e.charttime<=e.storetime AND e.storetime<t.cutoff
              AND med_category(e.medication) IS NOT NULL
        """)
        print("Matched eMAR events:", db.execute("SELECT count(*) FROM matched").fetchone()[0], flush=True)
        db.execute("CREATE INDEX temp.emar_join ON matched(subject_id,emar_id,emar_seq)")
        details = defaultdict(list)
        for pid, event, seq, dose, unit, route, withheld, administration in db.execute("""
            SELECT d.subject_id,d.emar_id,d.emar_seq,d.dose_given,d.dose_given_unit,d.route,
                   d.complete_dose_not_given,d.administration_type
            FROM emar_detail d CROSS JOIN matched e
            ON d.subject_id=e.subject_id AND d.emar_id=e.emar_id AND d.emar_seq=e.emar_seq
            WHERE d.dose_given IS NOT NULL OR d.route IS NOT NULL OR d.complete_dose_not_given IS NOT NULL
            ORDER BY d.subject_id,d.emar_id,d.parent_field_ordinal
        """):
            entry = dict(given_dose=dose, unit=unit, route=route, withheld=withheld, administration=administration)
            if entry not in details[pid,event,seq]:
                details[pid,event,seq].append(entry)
        for split, key, cutoff, pid, event, seq, observed, recorded, drug, status in db.execute(
                "SELECT * FROM matched ORDER BY cutoff,storetime,charttime,drug,event_txt"):
            end = datetime.fromisoformat(cutoff)
            observed_minutes = (end - datetime.fromisoformat(observed)).total_seconds() / 60
            recorded_minutes = (end - datetime.fromisoformat(recorded)).total_seconds() / 60
            if not 0 < recorded_minutes <= observed_minutes <= 1440:
                raise ValueError("Administration violates the frozen evidence cutoff")
            panels[split][key].append(dict(drug=drug, status=status, charted_minutes_before_result=round(observed_minutes, 2),
                                           recorded_minutes_before_result=round(recorded_minutes, 2),
                                           administration_detail=details[pid,event,seq]))
    coverage = {}
    for split, rows in panels.items():
        coverage[split] = dict(
            cases=len(rows),
            with_emar=sum(bool(events) for events in rows.values()),
            with_potassium_emar=sum(any(e["drug"] == "potassium_chloride" for e in events) for events in rows.values()),
            with_potassium_given_dose=sum(any(e["drug"] == "potassium_chloride" and
                                             any(d["given_dose"] for d in e["administration_detail"])
                                             for e in events) for events in rows.values()),
        )
    with output.open("x") as stream:
        json.dump(dict(dev_sha256=manifest["sha256"]["dev.parquet"], coverage=coverage, cases=panels), stream)
    print(json.dumps(coverage), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("data", "private", "raw", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    export(args.data, args.private, args.raw, args.output)
