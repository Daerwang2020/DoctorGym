"""Build the high-difficulty MIMIC-IV 24h Long-Horizon Multi-Organ ICU Diagnosis benchmark.

Constructs patient-disjoint Train/Dev/Test cohorts directly from /data/datasets/mimic-iv-icu/
(icustays.csv, sepsis3.csv, sofa.csv, inputevents.csv, outputevents.csv, procedureevents.csv, d_items.csv)
without leaking SOFA scores to the agent (exposing only raw clinical measurements across 5 queryable channels).
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import random

ARCHETYPES = ["sepsis3", "circulatory_shock", "respiratory_failure", "acute_kidney_injury", "stable"]
SYNDROMES = ["sepsis", "circulatory_shock", "respiratory_failure", "acute_kidney_injury", "coagulopathy_hepatic", "stable"]


def parse_ts(s):
    if not s or not s.strip():
        return None
    s = s.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def fnum(v):
    if v is None or v == "":
        return None
    try:
        x = float(v)
        return None if x != x else x
    except ValueError:
        return None


def inum(v):
    x = fnum(v)
    return None if x is None else int(round(x))


def split_for_subject(subject_id):
    h = int(hashlib.sha256(f"doctorgym-lh-icu-v1|{subject_id}".encode()).hexdigest()[:8], 16) % 100
    if h < 60:
        return "train"
    if h < 75:
        return "dev"
    return "test"


def load_icustays(icu_dir):
    stays = {}
    with (icu_dir / "icustays.csv").open() as f:
        for r in csv.DictReader(f):
            los = fnum(r.get("los"))
            if los is None or los < 1.8:  # Require >= ~43h ICU stay for 24h rounds + 12h lookahead
                continue
            sid = int(r["stay_id"])
            stays[sid] = {
                "stay_id": sid,
                "subject_id": int(r["subject_id"]),
                "hadm_id": int(r["hadm_id"]),
                "careunit": r.get("first_careunit", "ICU"),
                "intime": parse_ts(r["intime"]),
                "outtime": parse_ts(r["outtime"]),
                "los_days": round(los, 2),
                "split": split_for_subject(int(r["subject_id"])),
            }
    return stays


def load_sepsis3(icu_dir, stays):
    sepsis = {}
    p = icu_dir / "sepsis3.csv"
    if not p.exists():
        return sepsis
    with p.open() as f:
        for r in csv.DictReader(f):
            sid = inum(r.get("stay_id"))
            if sid not in stays:
                continue
            flag = str(r.get("sepsis3", "")).strip().lower()
            if flag not in ("t", "true", "1"):
                continue
            t = parse_ts(r.get("sofa_time") or r.get("suspected_infection_time"))
            if t and stays[sid]["intime"]:
                hr = (t - stays[sid]["intime"]).total_seconds() / 3600.0
                if sid not in sepsis or hr < sepsis[sid]:
                    sepsis[sid] = hr
    return sepsis


def scan_sofa(icu_dir, stays, sepsis_hr):
    """Stream sofa.csv once to find eligible stays with rich 36h trajectories and clear archetypes."""
    per_stay = defaultdict(dict)
    sofa_path = icu_dir / "sofa.csv"
    with sofa_path.open() as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        print(f"[build] sofa.csv columns ({len(cols)}): {sorted(cols)[:20]}...", flush=True)
        for r in reader:
            sid = inum(r.get("stay_id"))
            if sid not in stays:
                continue
            hr = inum(r.get("hr"))
            if hr is None or hr < 0 or hr > 44:
                continue
            # Keep compact hourly snapshot (raw measurements + organ subscores for GT only)
            rec = {
                "hr": hr,
                # Raw measurements (safe to expose via queryable channels)
                "map_min": fnum(r.get("meanbp_min")),
                "pf_novent": fnum(r.get("pao2fio2ratio_novent")),
                "pf_vent": fnum(r.get("pao2fio2ratio_vent")),
                "rate_ne": fnum(r.get("rate_norepinephrine")),
                "rate_epi": fnum(r.get("rate_epinephrine")),
                "rate_dopa": fnum(r.get("rate_dopamine")),
                "rate_dobut": fnum(r.get("rate_dobutamine")),
                "gcs_min": fnum(r.get("gcs_min")),
                "platelets_min": fnum(r.get("platelet_min")),
                "bilirubin_max": fnum(r.get("bilirubin_max")),
                "creatinine_max": fnum(r.get("creatinine_max")),
                "uo_24hr": fnum(r.get("uo_24hr")),
                # Organ subscores (GROUND TRUTH ONLY - NEVER exposed to model!)
                "_resp": inum(r.get("respiration_24hours")) or 0,
                "_coag": inum(r.get("coagulation_24hours")) or 0,
                "_liver": inum(r.get("liver_24hours")) or 0,
                "_cv": inum(r.get("cardiovascular_24hours")) or 0,
                "_cns": inum(r.get("cns_24hours")) or 0,
                "_renal": inum(r.get("renal_24hours")) or 0,
                "_sofa": inum(r.get("sofa_24hours")) or 0,
            }
            per_stay[sid][hr] = rec
    print(f"[build] loaded hourly SOFA trajectories for {len(per_stay)} stays", flush=True)

    candidates = defaultdict(list)  # (split, archetype) -> list of stay summaries
    for sid, hours in per_stay.items():
        if len(hours) < 32:
            continue
        # Evaluate 6 rounds starting at hr=4..24 (4h cadence), with lookahead to hr=36
        if not all(h in hours for h in (4, 8, 12, 16, 20, 24, 32)):
            continue
        # Require non-trivial raw observability across baseline + trajectory
        obs_cnt = sum(
            1 for h in range(4, 25, 4)
            if hours[h]["map_min"] is not None or hours[h]["creatinine_max"] is not None or hours[h]["uo_24hr"] is not None
        )
        if obs_cnt < 5:
            continue

        h0 = hours[4]
        base_sofa = h0["_sofa"]
        max_cv = max(hours[h]["_cv"] for h in range(8, 37) if h in hours)
        max_resp = max(hours[h]["_resp"] for h in range(8, 37) if h in hours)
        max_renal = max(hours[h]["_renal"] for h in range(8, 37) if h in hours)
        max_coag_liv = max(max(hours[h]["_coag"], hours[h]["_liver"]) for h in range(8, 37) if h in hours)
        max_sofa = max(hours[h]["_sofa"] for h in range(8, 37) if h in hours)

        d_cv = max_cv - h0["_cv"]
        d_resp = max_resp - h0["_resp"]
        d_renal = max_renal - h0["_renal"]
        d_sofa = max_sofa - base_sofa

        sep_h = sepsis_hr.get(sid)
        new_sepsis = sep_h is not None and 8.0 <= sep_h <= 34.0
        new_pressors = any(
            (hours[h]["rate_ne"] or 0) > 0 or (hours[h]["rate_epi"] or 0) > 0
            for h in range(10, 37) if h in hours
        ) and not ((h0["rate_ne"] or 0) > 0 or (h0["rate_epi"] or 0) > 0)
        new_vent = any(hours[h]["pf_vent"] is not None for h in range(10, 37) if h in hours) and (h0["pf_vent"] is None)

        arch = None
        onset_hr = None
        if new_sepsis and d_sofa >= 2:
            arch = "sepsis3"
            onset_hr = int(round(sep_h))
        elif (d_cv >= 2 and max_cv >= 3) or new_pressors:
            arch = "circulatory_shock"
            onset_hr = next((h for h in range(8, 37) if h in hours and (hours[h]["_cv"] - h0["_cv"] >= 2 or (hours[h]["rate_ne"] or 0) > 0)), 16)
        elif (d_resp >= 2 and max_resp >= 2) or (new_vent and max_resp >= 2):
            arch = "respiratory_failure"
            onset_hr = next((h for h in range(8, 37) if h in hours and (hours[h]["_resp"] - h0["_resp"] >= 2 or hours[h]["pf_vent"] is not None)), 16)
        elif d_renal >= 2 and max_renal >= 2:
            arch = "acute_kidney_injury"
            onset_hr = next((h for h in range(8, 37) if h in hours and hours[h]["_renal"] - h0["_renal"] >= 2), 16)
        elif (sep_h is None or sep_h < 0) and d_sofa <= 0 and max_sofa <= base_sofa and not new_pressors and not new_vent:
            # Stable control: match baseline severity (base_sofa >= 1 so it's NOT trivially healthy!)
            if 1 <= base_sofa <= 6:
                arch = "stable"
                onset_hr = None

        if arch:
            candidates[(stays[sid]["split"], arch)].append({
                "stay_id": sid,
                "subject_id": stays[sid]["subject_id"],
                "archetype": arch,
                "base_sofa": base_sofa,
                "max_sofa": max_sofa,
                "onset_hr": onset_hr,
                "sepsis_hr": round(sep_h, 1) if sep_h is not None else None,
            })

    return per_stay, candidates


def select_cohort(candidates, targets):
    """Select patient-disjoint stratified cohort with deterministic ordering."""
    selected = []
    used_subjects = set()
    for split, arch_counts in targets.items():
        for arch, want in arch_counts.items():
            pool = list(candidates[(split, arch)])
            pool.sort(key=lambda x: hashlib.sha256(f"sel|{split}|{arch}|{x['stay_id']}".encode()).hexdigest())
            picked = 0
            for item in pool:
                if item["subject_id"] in used_subjects:
                    continue
                used_subjects.add(item["subject_id"])
                selected.append(item)
                picked += 1
                if picked >= want:
                    break
            print(f"[build] selected {split}/{arch}: {picked}/{want} (pool={len(pool)})", flush=True)
    return selected


def load_item_labels(icu_dir):
    labels = {}
    with (icu_dir / "d_items.csv").open() as f:
        for r in csv.DictReader(f):
            labels[int(r["itemid"])] = (r.get("label", ""), r.get("category", ""))
    return labels


def enrich_events(icu_dir, stays, selected_sids, item_labels):
    """Stream procedureevents, outputevents, and inputevents ONLY for selected stay_ids."""
    procs = defaultdict(list)
    outputs = defaultdict(list)
    inputs = defaultdict(list)

    p_proc = icu_dir / "procedureevents.csv"
    if p_proc.exists():
        with p_proc.open() as f:
            for r in csv.DictReader(f):
                sid = inum(r.get("stay_id"))
                if sid not in selected_sids:
                    continue
                st = parse_ts(r.get("starttime"))
                if not st or not stays[sid]["intime"]:
                    continue
                hr = (st - stays[sid]["intime"]).total_seconds() / 3600.0
                if -2 <= hr <= 40:
                    lbl, cat = item_labels.get(inum(r.get("itemid")) or -1, ("", ""))
                    procs[sid].append({"hr": round(hr, 1), "label": lbl, "category": cat})

    p_out = icu_dir / "outputevents.csv"
    if p_out.exists():
        with p_out.open() as f:
            for r in csv.DictReader(f):
                sid = inum(r.get("stay_id"))
                if sid not in selected_sids:
                    continue
                ct = parse_ts(r.get("charttime"))
                val = fnum(r.get("value"))
                if not ct or val is None or not stays[sid]["intime"]:
                    continue
                hr = (ct - stays[sid]["intime"]).total_seconds() / 3600.0
                if -2 <= hr <= 40:
                    lbl, _ = item_labels.get(inum(r.get("itemid")) or -1, ("", ""))
                    outputs[sid].append({"hr": round(hr, 1), "label": lbl, "ml": round(val, 1)})

    p_in = icu_dir / "inputevents.csv"
    if p_in.exists():
        with p_in.open() as f:
            for r in csv.DictReader(f):
                sid = inum(r.get("stay_id"))
                if sid not in selected_sids:
                    continue
                st = parse_ts(r.get("starttime"))
                if not st or not stays[sid]["intime"]:
                    continue
                hr = (st - stays[sid]["intime"]).total_seconds() / 3600.0
                if -2 <= hr <= 40:
                    lbl, cat = item_labels.get(inum(r.get("itemid")) or -1, ("", ""))
                    amt = fnum(r.get("amount"))
                    uom = r.get("amountuom", "")
                    rate = fnum(r.get("rate"))
                    ruom = r.get("rateuom", "")
                    inputs[sid].append({
                        "hr": round(hr, 1), "label": lbl, "category": cat,
                        "amount": round(amt, 2) if amt is not None else None, "uom": uom,
                        "rate": round(rate, 3) if rate is not None else None, "rateuom": ruom,
                    })
    return procs, outputs, inputs


def round_gt(hours, hr, base_h0, sepsis_hr):
    """Compute ground-truth multi-label syndromes, 12h deterioration target, and indicated escalation."""
    # Look ahead [hr, hr+12] for imminent deterioration risk
    fut = [hours[h] for h in range(hr, hr + 13) if h in hours]
    cur = hours[hr]
    max_sofa_fut = max((x["_sofa"] for x in fut), default=cur["_sofa"])
    max_cv_fut = max((x["_cv"] for x in fut), default=cur["_cv"])
    max_resp_fut = max((x["_resp"] for x in fut), default=cur["_resp"])
    max_renal_fut = max((x["_renal"] for x in fut), default=cur["_renal"])

    deteriorating_12h = (
        (max_sofa_fut - base_h0["_sofa"] >= 2)
        or (sepsis_hr is not None and hr - 2 <= sepsis_hr <= hr + 12)
        or (max_cv_fut - base_h0["_cv"] >= 2 and max_cv_fut >= 3)
        or (max_resp_fut - base_h0["_resp"] >= 2 and max_resp_fut >= 2)
        or (max_renal_fut - base_h0["_renal"] >= 2 and max_renal_fut >= 2)
    )

    # Syndromes present by hour hr (or imminent within 4h)
    win = [hours[h] for h in range(max(4, hr - 4), hr + 5) if h in hours]
    syndromes = []
    if sepsis_hr is not None and sepsis_hr <= hr + 4:
        syndromes.append("sepsis")
    if any(x["_cv"] >= 3 or (x["_cv"] - base_h0["_cv"] >= 2) or (x["rate_ne"] or 0) > 0 for x in win):
        syndromes.append("circulatory_shock")
    if any(x["_resp"] >= 3 or (x["_resp"] - base_h0["_resp"] >= 2 and x["_resp"] >= 2) for x in win):
        syndromes.append("respiratory_failure")
    if any(x["_renal"] >= 3 or (x["_renal"] - base_h0["_renal"] >= 2 and x["_renal"] >= 2) for x in win):
        syndromes.append("acute_kidney_injury")
    if any(x["_coag"] >= 2 or x["_liver"] >= 2 for x in win):
        syndromes.append("coagulopathy_hepatic")
    if not syndromes:
        syndromes = ["stable"]

    # Indicated escalation priority
    if "circulatory_shock" in syndromes and (max_cv_fut >= 3 or any((x["rate_ne"] or 0) > 0 for x in fut)):
        esc = "vasopressor_escalation"
    elif "respiratory_failure" in syndromes and any(x["pf_vent"] is not None or x["_resp"] >= 3 for x in fut):
        esc = "respiratory_ventilation_support"
    elif "sepsis" in syndromes:
        esc = "fluid_or_abx_resuscitation"
    elif "acute_kidney_injury" in syndromes and max_renal_fut >= 3:
        esc = "renal_support"
    elif deteriorating_12h:
        esc = "increase_monitoring"
    else:
        esc = "continue_routine"

    return {
        "deteriorating_12h": int(deteriorating_12h),
        "syndromes": syndromes,
        "escalation": esc,
        "sofa_now": cur["_sofa"],
        "sofa_max_12h": max_sofa_fut,
    }


def build_case_record(stay_meta, sel, hours, procs, outputs, inputs):
    sid = sel["stay_id"]
    h0 = hours[4]
    rounds = []
    for r_idx, hr in enumerate((4, 8, 12, 16, 20, 24), start=1):
        w_start = hr - 4
        # Channel 1: Hemodynamics (raw MAP + vasopressor infusion rates)
        hemo = []
        for h in range(max(0, w_start), hr + 1):
            if h not in hours:
                continue
            x = hours[h]
            entry = {"hr": h}
            if x["map_min"] is not None:
                entry["map_min_mmHg"] = round(x["map_min"], 1)
            for k, col in (("norepi_mcg_kg_min", "rate_ne"), ("epi_mcg_kg_min", "rate_epi"),
                           ("dopa_mcg_kg_min", "rate_dopa"), ("dobut_mcg_kg_min", "rate_dobut")):
                if x[col] is not None and x[col] > 0:
                    entry[k] = round(x[col], 4)
            if len(entry) > 1:
                hemo.append(entry)

        # Channel 2: Respiratory & Neuro (raw PaO2/FiO2 + ventilation status + GCS)
        resp_neuro = []
        for h in range(max(0, w_start), hr + 1):
            if h not in hours:
                continue
            x = hours[h]
            entry = {"hr": h}
            if x["pf_novent"] is not None:
                entry["pao2_fio2_nonvent"] = round(x["pf_novent"], 1)
            if x["pf_vent"] is not None:
                entry["pao2_fio2_vent"] = round(x["pf_vent"], 1)
                entry["on_mechanical_vent"] = True
            if x["gcs_min"] is not None:
                entry["gcs_min"] = int(x["gcs_min"])
            if len(entry) > 1:
                resp_neuro.append(entry)

        # Channel 3: Organ Labs (raw creatinine, platelets, bilirubin — NO SOFA scores!)
        labs = []
        for h in range(max(0, w_start), hr + 1):
            if h not in hours:
                continue
            x = hours[h]
            entry = {"hr": h}
            if x["creatinine_max"] is not None:
                entry["creatinine_mg_dL"] = round(x["creatinine_max"], 2)
            if x["platelets_min"] is not None:
                entry["platelets_K_uL"] = round(x["platelets_min"], 1)
            if x["bilirubin_max"] is not None:
                entry["bilirubin_mg_dL"] = round(x["bilirubin_max"], 2)
            if len(entry) > 1:
                labs.append(entry)

        # Channel 4: Fluids & Urine Output
        uo_events = [o for o in outputs[sid] if w_start < o["hr"] <= hr]
        uo_4h_ml = round(sum(o["ml"] for o in uo_events), 1) if uo_events else None
        uo_24h = hours[hr]["uo_24hr"]
        fluid_in = [i for i in inputs[sid] if w_start < i["hr"] <= hr and "fluid" in (i["category"] or "").lower()]
        fluids_renal = {
            "window_hr": [w_start, hr],
            "urine_output_4h_ml": uo_4h_ml,
            "urine_output_24h_ml": round(uo_24h, 1) if uo_24h is not None else None,
            "recent_outputs": uo_events[-6:],
            "iv_fluids_count": len(fluid_in),
            "iv_fluids_sample": fluid_in[-4:],
        }

        # Channel 5: Medications, Antibiotics, Vasopressors & Procedures
        med_ev = [i for i in inputs[sid] if w_start < i["hr"] <= hr]
        proc_ev = [p for p in procs[sid] if w_start < p["hr"] <= hr]
        # Keep salient clinical meds (antibiotics, vasopressors, sedatives, electrolytes, fluids)
        meds_procs = {
            "window_hr": [w_start, hr],
            "active_infusions_and_meds": med_ev[-10:],
            "procedures": proc_ev[-8:],
        }

        gt = round_gt(hours, hr, h0, sel["sepsis_hr"])
        rounds.append({
            "round": r_idx,
            "icu_hour": hr,
            "handoff": f"ICU Hour {hr} ({stay_meta['careunit']}). Round {r_idx}/6 longitudinal reassessment.",
            "channels": {
                "hemodynamics": hemo,
                "respiratory_neuro": resp_neuro,
                "organ_labs": labs,
                "fluids_renal": fluids_renal,
                "meds_procedures": meds_procs,
            },
            "ground_truth": gt,
        })

    # Final stay-level target (union of true acute syndromes over 24h + 12h lookahead, or stable)
    final_gt = rounds[-1]["ground_truth"]
    ever_deteriorated = any(r["ground_truth"]["deteriorating_12h"] for r in rounds)
    return {
        "case_id": f"lh_icu_{hashlib.sha256(str(sid).encode()).hexdigest()[:12]}",
        "split": stay_meta["split"],
        "careunit": stay_meta["careunit"],
        "archetype": sel["archetype"],
        "onset_hr": sel["onset_hr"],
        "ever_deteriorated": ever_deteriorated,
        "rounds": rounds,
        "final_ground_truth": final_gt,
    }


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--icu-dir", type=Path, default=Path("/data/datasets/mimic-iv-icu"))
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "private/long-horizon-icu-v1")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stays = load_icustays(args.icu_dir)
    print(f"[build] loaded {len(stays)} eligible ICU stays (>=43h)", flush=True)
    sepsis_hr = load_sepsis3(args.icu_dir, stays)
    print(f"[build] loaded {len(sepsis_hr)} sepsis3 stays", flush=True)
    per_stay, candidates = scan_sofa(args.icu_dir, stays, sepsis_hr)

    targets = {
        "test":  {"sepsis3": 20, "circulatory_shock": 25, "respiratory_failure": 25, "acute_kidney_injury": 20, "stable": 30},
        "dev":   {"sepsis3": 8,  "circulatory_shock": 8,  "respiratory_failure": 8,  "acute_kidney_injury": 8,  "stable": 12},
        "train": {"sepsis3": 30, "circulatory_shock": 35, "respiratory_failure": 35, "acute_kidney_injury": 30, "stable": 50},
    }
    selected = select_cohort(candidates, targets)
    selected_sids = {x["stay_id"] for x in selected}
    item_labels = load_item_labels(args.icu_dir)
    procs, outputs, inputs = enrich_events(args.icu_dir, stays, selected_sids, item_labels)

    cases = [build_case_record(stays[x["stay_id"]], x, per_stay[x["stay_id"]], procs, outputs, inputs) for x in selected]
    cases_path = args.out_dir / "cases.json"
    cases_path.write_text(json.dumps(cases, ensure_ascii=False))

    # Non-PHI aggregate manifest
    by_split = Counter((c["split"], c["archetype"]) for c in cases)
    summary = {
        "version": "long-horizon-icu-v1",
        "total_cases": len(cases),
        "rounds_per_case": 6,
        "cases_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(),
        "counts": {f"{s}/{a}": n for (s, a), n in sorted(by_split.items())},
        "test_total": sum(1 for c in cases if c["split"] == "test"),
        "dev_total": sum(1 for c in cases if c["split"] == "dev"),
        "train_total": sum(1 for c in cases if c["split"] == "train"),
    }
    (args.out_dir / "manifest_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
