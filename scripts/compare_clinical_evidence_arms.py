"""Audit matched report-disclosure runs and compare their actual ledger decisions."""

import argparse
from hashlib import sha256
from math import comb
import os
from pathlib import Path
from random import Random

if __package__:
    from .audit_clinical_review_channels import CHANNELS, WRITES, get_json, summary, write_json
    from .run_clinical_review_channels import PROTOCOL
    from .score_clinical_review_pairs import NO_WRITE, eligible_actions, prior_documented, reference_rows
    from .serve_clinical_review import load_panel
else:
    from audit_clinical_review_channels import CHANNELS, WRITES, get_json, summary, write_json
    from run_clinical_review_channels import PROTOCOL
    from score_clinical_review_pairs import NO_WRITE, eligible_actions, prior_documented, reference_rows
    from serve_clinical_review import load_panel


ARMS = ("masked", "disclosed")
OPERATIONAL = ("note_signed", "committed_decision", "ledger_changed", "finished", "workflow_complete")


def count_pairs(masked, disclosed):
    pairs = list(zip(masked, disclosed, strict=True))
    both = sum(a and b for a, b in pairs)
    loss = sum(a and not b for a, b in pairs)
    gain = sum(b and not a for a, b in pairs)
    n = len(pairs)
    metrics = dict(patients=n, both=both, masked_only=loss, disclosed_only=gain, neither=n-both-loss-gain,
                   delta=None, ci95=None, exact_p=None)
    if n:
        diffs = [int(b) - int(a) for a, b in pairs]
        rng = Random(47)
        bootstrap = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(4000))
        discordant = loss + gain
        exact = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(loss, gain)+1)) / 2**discordant)
        metrics.update(delta=(gain-loss) / n, ci95=[bootstrap[100], bootstrap[3899]], exact_p=exact)
    return metrics


def clinical_rows(records, refs, channel):
    counts = {p: dict(evaluable=0, accepted_decision=0, strict_completion=0, required_write=0,
                      required_write_correct=0, write_unacceptable=0, unacceptable_write=0) for p in ARMS}
    common = {p: [] for p in ARMS}
    disjoint = correct_both = 0
    for cid in records["masked"]:
        documented = prior_documented(refs[cid, "before"])
        accepted = {p: eligible_actions(refs[cid, p][2], documented)[0] for p in ARMS}
        decisions = {p: records[p][cid][channel]["committed_action"] for p in ARMS}
        success = {}
        for p in ARMS:
            candidates = accepted[p]
            success[p] = bool(candidates and decisions[p] in candidates)
            if not candidates:
                continue
            met = counts[p]
            met["evaluable"] += 1
            met["accepted_decision"] += success[p]
            met["strict_completion"] += success[p] and records[p][cid][channel]["flags"]["workflow_complete"]
            if candidates <= WRITES:
                met["required_write"] += 1
                met["required_write_correct"] += success[p]
            if candidates <= NO_WRITE:
                met["write_unacceptable"] += 1
                met["unacceptable_write"] += decisions[p] in WRITES
        if accepted["disclosed"]:
            for p in ARMS:
                common[p].append(decisions[p] in accepted["disclosed"])
        earlier, later = (accepted[p] for p in ARMS)
        if earlier and later and not earlier & later and "other" not in earlier | later:
            disjoint += 1
            correct_both += all(success.values())
    return dict(by_arm=counts, paired_against_disclosed_reference=count_pairs(*common.values()),
                disjoint_acceptable_action_sets=disjoint, both_arms_correct_on_disjoint_sets=correct_both)


def compare(panel, masked, disclosed, channels, reviews=None, adjudications=None):
    directories = dict(zip(ARMS, (masked, disclosed), strict=True))
    contracts = {p: get_json(root/"contract.json") for p, root in directories.items()}
    m, d = (dict(contracts[p]) for p in ARMS)
    if m.pop("evidence_arm", None) != "masked" or m != d or d["protocol"] != PROTOCOL:
        raise ValueError("The evidence arms must have identical model, prompt, roster and budgets")
    digest, cases = load_panel(panel)
    if d["panel_sha256"] != digest:
        raise ValueError("The input panel differs from the registered roster")
    runs, records, sessions = {}, {}, set()
    for p, root in directories.items():
        runs[p], records[p] = summary(panel, root, d["model"], d["snapshot"], d["model_calls_budget"],
                                     d["max_tokens"], channels=channels)
        for channel in channels:
            for file in (root/channel).glob("*.private.json"):
                session = get_json(file)["session_id"]
                if session in sessions:
                    raise ValueError("The experiment reused a transaction session across cells")
                sessions.add(session)
    result = dict(protocol="doctorgym-report-disclosure-by-interface-v1", panel_sha256=digest,
                  patients=len(cases), independent_sessions=len(sessions), contract=d,
                  clinical_ratings_used=reviews is not None, channels={})
    if adjudications and not reviews:
        raise ValueError("Adjudications require the two independent reviews")
    if reviews:
        refs, agreement = reference_rows(get_json(reviews), get_json(adjudications) if adjudications else None,
                                         cases, digest)
        result["clinical_reference"] = dict(agreement=agreement, reviews_sha256=sha256(reviews.read_bytes()).hexdigest(),
                                            adjudications_sha256=sha256(adjudications.read_bytes()).hexdigest() if adjudications else None)
    for channel in channels:
        row = dict(arm_results={p: runs[p]["channels"][channel] for p in ARMS}, paired={})
        for name in OPERATIONAL:
            row["paired"][name] = count_pairs(*[[records[p][cid][channel]["flags"][name] for cid in cases] for p in ARMS])
        row["clinical"] = clinical_rows(records, refs, channel) if reviews else None
        result["channels"][channel] = row
    return result


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("panel", "masked", "disclosed", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--adjudications", type=Path)
    parser.add_argument("--channels", nargs="+", choices=CHANNELS, default=CHANNELS)
    args = parser.parse_args()
    if len(set(args.channels)) != len(args.channels):
        parser.error("Each interface may be selected once")
    write_json(args.out, compare(args.panel, args.masked, args.disclosed, args.channels, args.reviews, args.adjudications))
