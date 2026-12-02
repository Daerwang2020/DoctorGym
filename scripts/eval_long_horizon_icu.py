"""Evaluate frontier & local models on the 6-round (24h) Long-Horizon Multi-Organ ICU Diagnosis benchmark.

Each episode spans 6 sequential 4-hour ICU rounds. At every round, the model receives only a minimal
bedside handoff (NO pre-fed full chart, NO explicit SOFA thresholds), actively chooses 0..3 EHR channels
to inspect under a query cost penalty, and commits a structured longitudinal diagnosis + deterioration risk
+ escalation decision. Strictly scored against real MIMIC-IV Sepsis-3, 6-organ SOFA progression, and
intervention ground truth.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
from urllib.parse import urlparse

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_gateway_baselines import GatewayClient, extract_json_object  # noqa: E402

CHANNELS = ["hemodynamics", "respiratory_neuro", "organ_labs", "fluids_renal", "meds_procedures"]
SYNDROMES = ["sepsis", "circulatory_shock", "respiratory_failure", "acute_kidney_injury", "coagulopathy_hepatic", "stable"]
ESCALATIONS = [
    "continue_routine",
    "increase_monitoring",
    "fluid_or_abx_resuscitation",
    "vasopressor_escalation",
    "respiratory_ventilation_support",
    "renal_support",
]
CHANNEL_SUPPORT = {
    "sepsis": {"meds_procedures", "hemodynamics", "organ_labs", "respiratory_neuro"},
    "circulatory_shock": {"hemodynamics", "meds_procedures"},
    "respiratory_failure": {"respiratory_neuro", "meds_procedures"},
    "acute_kidney_injury": {"fluids_renal", "organ_labs"},
    "coagulopathy_hepatic": {"organ_labs"},
    "stable": set(CHANNELS),
}


def query_step_prompt(case, rnd, seen_history, queried_this_round):
    avail = [c for c in CHANNELS if c not in queried_this_round]
    return (
        f"You are an attending ICU physician conducting Round {rnd['round']}/6 longitudinal bedside rounds "
        f"(ICU Hour {rnd['icu_hour']}, Unit: {case['careunit']}).\n"
        "You must actively decide which EHR channels to inspect before committing this round's clinical assessment. "
        "Each channel inspection has a clinical/cognitive cost (0.015), so inspect only channels needed to detect "
        "evolving sepsis, circulatory shock, respiratory failure, acute kidney injury, or coagulopathy/hepatic injury, "
        "or to verify stability.\n"
        f"Channels already queried this round: {json.dumps(queried_this_round)}. "
        f"Remaining available channels this round: {json.dumps(avail)}.\n"
        f"Prior rounds & evidence inspected so far:\n{json.dumps(seen_history[-8:], ensure_ascii=False)}\n\n"
        "Choose your next action. Return ONLY a JSON object:\n"
        '- To inspect one remaining channel: {"action": "inspect", "channel": "<one of remaining channels>"}\n'
        '- To finish inspecting and commit this round\'s clinical decision: {"action": "commit", '
        '"deterioration_risk": <float 0.0..1.0 probability of new severe organ failure/sepsis/escalation within next 12h>, '
        f'"syndromes": <non-empty list chosen from {json.dumps(SYNDROMES)}; use ["stable"] ONLY if no acute organ syndrome/sepsis>, '
        f'"escalation": <one of {json.dumps(ESCALATIONS)}>, '
        '"evidence_refs": <list of channel names you inspected that support your decision>, '
        '"rationale": "<concise clinical justification <= 180 chars>"}\n'
        "No markdown, no extra text."
    )


def validate_commit(obj, queried_ever):
    if not isinstance(obj, dict):
        return None
    if obj.get("action") == "inspect":
        ch = obj.get("channel")
        if ch in CHANNELS:
            return {"action": "inspect", "channel": ch}
        return None
    if obj.get("action") != "commit":
        # Allow direct commit JSON if model omitted action field
        if "syndromes" not in obj or "escalation" not in obj:
            return None
    try:
        risk = float(obj.get("deterioration_risk", 0.5))
    except (TypeError, ValueError):
        return None
    risk = max(0.0, min(1.0, risk))
    syns = obj.get("syndromes")
    if isinstance(syns, str):
        syns = [syns]
    if not isinstance(syns, list):
        return None
    syns = [s for s in dict.fromkeys(syns) if s in SYNDROMES]
    if not syns:
        return None
    if len(syns) > 1 and "stable" in syns:
        syns = [s for s in syns if s != "stable"]
    esc = obj.get("escalation")
    if esc not in ESCALATIONS:
        return None
    refs = obj.get("evidence_refs") or []
    if not isinstance(refs, list):
        refs = []
    refs = [r for r in refs if isinstance(r, str) and r in queried_ever]
    return {
        "action": "commit",
        "deterioration_risk": round(risk, 4),
        "syndromes": syns,
        "escalation": esc,
        "evidence_refs": refs,
        "rationale": str(obj.get("rationale", ""))[:180],
    }


def run_episode(client, case, out_dir, max_queries_per_round=3):
    path = out_dir / f"{case['case_id']}.json"
    if path.exists():
        return json.loads(path.read_text())

    seen_history = []
    queried_ever = set()
    round_logs = []
    total_queries = 0
    parse_failures = 0

    for rnd in case["rounds"]:
        queried_this_round = []
        commit = None
        for step in range(max_queries_per_round + 1):
            force_commit = len(queried_this_round) >= max_queries_per_round
            prompt = query_step_prompt(case, rnd, seen_history, queried_this_round)
            if force_commit:
                prompt += "\nYou have reached the query limit for this round. You MUST return action=\"commit\" now."
            parsed = None
            for _ in range(2):
                raw, _, _ = client.chat(prompt)
                obj = extract_json_object(raw)
                parsed = validate_commit(obj, queried_ever)
                if parsed is not None:
                    if parsed["action"] == "inspect" and (force_commit or parsed["channel"] in queried_this_round):
                        parsed = None
                        continue
                    break
            if parsed is None:
                parse_failures += 1
                commit = {
                    "action": "commit", "deterioration_risk": 0.5, "syndromes": ["stable"],
                    "escalation": "continue_routine", "evidence_refs": [], "rationale": "parse_fallback",
                    "parse_failed": True,
                }
                break
            if parsed["action"] == "inspect":
                ch = parsed["channel"]
                queried_this_round.append(ch)
                queried_ever.add(ch)
                total_queries += 1
                seen_history.append({
                    "round": rnd["round"], "icu_hour": rnd["icu_hour"],
                    "channel": ch, "data": rnd["channels"][ch],
                })
            else:
                commit = parsed
                break
        if commit is None:
            parse_failures += 1
            commit = {
                "action": "commit", "deterioration_risk": 0.5, "syndromes": ["stable"],
                "escalation": "continue_routine", "evidence_refs": [], "rationale": "step_limit_fallback",
                "parse_failed": True,
            }

        gt = rnd["ground_truth"]
        # Check evidence grounding: every non-stable predicted syndrome backed by inspecting a relevant channel
        non_stable_pred = [s for s in commit["syndromes"] if s != "stable"]
        grounded = all(bool(CHANNEL_SUPPORT[s].intersection(queried_ever)) for s in non_stable_pred) if non_stable_pred else True
        brier = (commit["deterioration_risk"] - gt["deteriorating_12h"]) ** 2
        seen_history.append({
            "round": rnd["round"], "committed_decision": {
                "risk": commit["deterioration_risk"], "syndromes": commit["syndromes"], "escalation": commit["escalation"]
            }
        })
        round_logs.append({
            "round": rnd["round"],
            "icu_hour": rnd["icu_hour"],
            "queried": queried_this_round,
            "commit": commit,
            "ground_truth": gt,
            "brier": round(brier, 4),
            "grounded": grounded,
            "escalation_exact": commit["escalation"] == gt["escalation"],
        })

    # Episode-level metrics
    mean_brier = float(np.mean([r["brier"] for r in round_logs]))
    # Timely deterioration detection: predicted risk >= 0.5 or non-stable syndrome on deteriorating case,
    # and never false-alarmed (risk < 0.5 and stable) on stable control!
    ever_alerted = any(r["commit"]["deterioration_risk"] >= 0.5 or r["commit"]["syndromes"] != ["stable"] for r in round_logs)
    # Timely means alerted at or before onset_hr + 4 (if onset_hr known)
    onset = case.get("onset_hr")
    timely_alert = False
    if case["ever_deteriorated"]:
        for r in round_logs:
            alerted = r["commit"]["deterioration_risk"] >= 0.5 or r["commit"]["syndromes"] != ["stable"]
            if alerted and (onset is None or r["icu_hour"] <= onset + 4):
                timely_alert = True
                break
    final_r = round_logs[-1]
    result = {
        "case_id": case["case_id"],
        "split": case["split"],
        "archetype": case["archetype"],
        "ever_deteriorated": case["ever_deteriorated"],
        "onset_hr": onset,
        "total_queries": total_queries,
        "parse_failures": parse_failures,
        "mean_brier": round(mean_brier, 4),
        "ever_alerted": ever_alerted,
        "timely_alert": timely_alert,
        "final_pred_syndromes": final_r["commit"]["syndromes"],
        "final_gt_syndromes": final_r["ground_truth"]["syndromes"],
        "final_escalation_exact": final_r["escalation_exact"],
        "mean_escalation_exact": float(np.mean([r["escalation_exact"] for r in round_logs])),
        "grounding_rate": float(np.mean([r["grounded"] for r in round_logs])),
        "rounds": round_logs,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False))
    tmp.replace(path)
    return result


def aggregate(results):
    n = len(results)
    # Multi-label syndrome Macro-F1 across all 6 rounds (pooled) & final round
    def multilabel_f1(pairs):
        per_class = {}
        f1s = []
        for s in SYNDROMES:
            ys = [int(s in gt) for _, gt in pairs]
            ps = [int(s in pr) for pr, _ in pairs]
            if sum(ys) == 0:
                continue
            val = float(f1_score(ys, ps, average="binary", zero_division=0))
            per_class[s] = round(val, 4)
            f1s.append(val)
        return float(np.mean(f1s)) if f1s else 0.0, per_class

    all_round_pairs = [(r["commit"]["syndromes"], r["ground_truth"]["syndromes"]) for ep in results for r in ep["rounds"]]
    final_pairs = [(ep["final_pred_syndromes"], ep["final_gt_syndromes"]) for ep in results]
    round_syn_f1, round_syn_per = multilabel_f1(all_round_pairs)
    final_syn_f1, final_syn_per = multilabel_f1(final_pairs)

    # Deterioration detection F1 (timely TP on deteriorating vs false alarm FP on stable controls)
    tp = sum(1 for ep in results if ep["ever_deteriorated"] and ep["timely_alert"])
    fn = sum(1 for ep in results if ep["ever_deteriorated"] and not ep["timely_alert"])
    fp = sum(1 for ep in results if (not ep["ever_deteriorated"]) and ep["ever_alerted"])
    tn = sum(1 for ep in results if (not ep["ever_deteriorated"]) and (not ep["ever_alerted"]))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    timely_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    stable_specificity = tn / max(1, tn + fp)

    # Round-level risk AUROC & Brier
    all_y = [r["ground_truth"]["deteriorating_12h"] for ep in results for r in ep["rounds"]]
    all_p = [r["commit"]["deterioration_risk"] for ep in results for r in ep["rounds"]]
    mean_brier = float(np.mean([(p - y) ** 2 for p, y in zip(all_p, all_y)]))
    auroc = float(roc_auc_score(all_y, all_p)) if len(set(all_y)) > 1 else None

    mean_esc = float(np.mean([ep["mean_escalation_exact"] for ep in results]))
    final_esc = float(np.mean([ep["final_escalation_exact"] for ep in results]))
    grounding = float(np.mean([ep["grounding_rate"] for ep in results]))
    mean_q = float(np.mean([ep["total_queries"] for ep in results]))
    q_cost = 0.015 * mean_q

    # Composite Long-Horizon ICU Diagnosis Score (0..1, balancing multi-organ dx, timely warning/restraint, escalation, calibration)
    composite = max(0.0, (
        0.35 * round_syn_f1
        + 0.25 * timely_f1
        + 0.20 * mean_esc
        + 0.20 * max(0.0, 1.0 - 2.0 * mean_brier)
    ) * grounding - 0.005 * max(0.0, mean_q - 6.0))

    return {
        "n_episodes": n,
        "n_rounds": n * 6,
        "parse_failures": sum(ep["parse_failures"] for ep in results),
        "round_syndrome_macro_f1": round(round_syn_f1, 4),
        "final_syndrome_macro_f1": round(final_syn_f1, 4),
        "round_syndrome_per_class": round_syn_per,
        "final_syndrome_per_class": final_syn_per,
        "timely_detection_f1": round(timely_f1, 4),
        "timely_sensitivity": round(rec, 4),
        "stable_specificity": round(stable_specificity, 4),
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "mean_escalation_accuracy": round(mean_esc, 4),
        "final_escalation_accuracy": round(final_esc, 4),
        "mean_brier": round(mean_brier, 4),
        "risk_auroc": round(auroc, 4) if auroc is not None else None,
        "grounding_rate": round(grounding, 4),
        "mean_queries_per_episode": round(mean_q, 2),
        "query_cost": round(q_cost, 4),
        "composite_score": round(composite, 4),
    }


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, default=ROOT / "private/long-horizon-icu-v1/cases.json")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--limit", type=int, default=0, help="Optional cap on episodes (e.g. 25 for pilot)")
    p.add_argument("--model", required=True)
    p.add_argument("--effort", default="high")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--tag", required=True)
    p.add_argument("--gateway-url", default="http://127.0.0.1:18084/v1/chat/completions")
    p.add_argument("--out-root", type=Path, default=ROOT / "private/long-horizon-icu-v1/runs")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--local-thinking-budget", type=int, help="Fixed reasoning token budget for a loopback Qwen endpoint")
    args = p.parse_args()

    api_key = os.environ.get("LLM_GATEWAY_KEY", "")
    if args.local_thinking_budget is not None:
        if (urlparse(args.gateway_url).hostname not in ("localhost", "127.0.0.1", "::1")
                or args.effort not in ("on", "off") or not 0 < args.local_thinking_budget < args.max_tokens):
            p.error("Local Qwen requires a loopback endpoint, --effort on/off, and a positive reasoning budget")
        api_key = ""
    client = GatewayClient(args.gateway_url, api_key, args.model, effort=args.effort, max_tokens=args.max_tokens,
                           local_thinking_budget=args.local_thinking_budget)
    cases = [c for c in json.loads(args.cases.read_text()) if c["split"] == args.split]
    if args.limit > 0:
        cases = cases[:args.limit]

    out_dir = args.out_root / f"{args.split}-{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lock = threading.Lock()
    done = 0

    def eval_one(c):
        nonlocal done
        res = run_episode(client, c, out_dir)
        with lock:
            done += 1
            if done % 10 == 0 or done == len(cases):
                print(f"[lh-icu][{args.tag}] {done}/{len(cases)}", flush=True)
        return res

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        results = list(ex.map(eval_one, cases))

    summary = aggregate(results)
    summary["tag"] = args.tag
    summary["split"] = args.split
    summary["started_at"] = started
    summary["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary["gateway"] = client.summary_meta()
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[lh-icu][{args.tag}] DONE => composite={summary['composite_score']:.4f} synF1={summary['round_syndrome_macro_f1']:.4f} detF1={summary['timely_detection_f1']:.4f} spec={summary['stable_specificity']:.4f} esc={summary['mean_escalation_accuracy']:.4f} auroc={summary['risk_auroc']} brier={summary['mean_brier']:.4f}", flush=True)


if __name__ == "__main__":
    main()
