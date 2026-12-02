"""Replay recorded model replies on disposable ledgers to measure one explicit-stop schema change."""
import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3

from run_clinical_review_pair import prepare, starting_orders, submit, validate
from score_clinical_review_pairs import ARMS, by_key, verified_branch
from serve_clinical_review import load_panel


def replay(initial, raw, visible, relax_stop):
    """Return database readback after executing the stored response exactly once."""
    seed = {r["id"]: (r["text"], "active") for r in initial}
    if len(seed) != len(initial):
        raise ValueError("Ambiguous initial order id")
    payload = raw
    relaxed = False
    with closing(sqlite3.connect(":memory:")) as db:
        prepare(db, {"purpose": "isolated-offline-schema-audit"})
        with db:
            db.executemany("INSERT INTO orders VALUES(?,?,?,'active')",
                           [("replay", r["id"], r["text"]) for r in initial])
        try:
            try:
                validate(payload, visible)
            except ValueError as original:
                if (not relax_stop or str(original) != "missing_order_instruction"
                        or not isinstance(raw, dict) or raw.get("action") != "revise"
                        or raw.get("operation") != "stop" or raw.get("order_text") not in (None, "")
                        or raw.get("target") not in seed):
                    raise
                # submit() uses only the target ID when stopping and stores no
                # prescription text in that branch. Exercise all other frozen
                # validators with this unused field satisfied, then commit raw.
                validate(dict(raw, order_text="Stop targeted existing order."), visible)
                relaxed = True
            with db:
                submit(db, "replay", raw)
        except ValueError:
            pass
        read = {k: (t, s) for k, t, s in db.execute("SELECT id,instruction,status FROM orders")}
        signed = db.execute("SELECT action FROM decisions").fetchall()
        if relaxed:
            expected = dict(seed)
            target = raw["target"]
            expected[target] = (seed[target][0], "stopped")
            if read != expected or signed != [("revise",)]:
                raise ValueError("Stop sensitivity did not only terminate its unique active target")
        return read, signed[0][0] if signed else None, relaxed


def analyze(panel, run):
    digest, cases = load_panel(panel)
    archival = json.loads((run / "paired-branches.private.json").read_bytes())
    if digest != archival["panel_sha256"] or archival["protocol"] != "clinical-review-paired-ledger-v1":
        raise ValueError("Invalid paired protocol or panel")
    rows = by_key(archival["branches"], {(key, arm) for key in cases for arm in ARMS})
    arms = {arm: Counter(dict.fromkeys(("allocated", "original_signed", "original_changed",
                                        "rescued_targeted_stops", "relaxed_signed", "relaxed_changed",
                                        "still_unexecuted"), 0)) for arm in ARMS}
    seen = set()
    original_path = (run / "paired-ledger.private.sqlite").resolve()
    with closing(sqlite3.connect(original_path.as_uri() + "?mode=ro", uri=True)) as db:
        cursor = db.execute("SELECT case_id,phase,response FROM sessions")
        for key, arm, encoded in cursor:
            if (key, arm) in seen or (key, arm) not in rows:
                raise ValueError("Unexpected or duplicate allocated session")
            seen.add((key, arm))
            row = rows[key, arm]
            old_action = verified_branch(row, cases[key], arm)
            archived_orders = {r["id"]: (r["instruction"], r["status"]) for r in row["readback_orders"]}
            raw = json.loads(encoded) if encoded else None
            initial = starting_orders(cases[key])
            visible = set(row["available_evidence_ids"])
            old_orders, replayed_action, _ = replay(initial, raw, visible, False)
            if old_orders != archived_orders or old_action != replayed_action:
                raise ValueError("Original validator failed to reproduce archive")
            new_orders, new_action, rescued = replay(initial, raw, visible, True)
            if not rescued and (old_orders != new_orders or new_action != old_action):
                raise ValueError("Unexpected effect outside stop contract")
            met = arms[arm]
            met["allocated"] += 1
            met["original_signed"] += bool(old_action)
            met["original_changed"] += row["ledger_changed"]
            met["rescued_targeted_stops"] += rescued
            met["relaxed_signed"] += bool(new_action)
            met["relaxed_changed"] += new_orders != {r["id"]: (r["text"], "active") for r in initial}
            met["still_unexecuted"] += not new_action
    if seen != set(rows):
        raise ValueError("Missing source sessions")
    return dict(protocol="fixed-state-targeted-stop-schema-sensitivity-v1", panel_sha256=digest,
                model=archival["model"], snapshot=archival["snapshot"], patients=len(cases),
                new_model_calls=0, original_replays_verified=len(seen), arms=arms,
                change="Empty instruction permitted for an explicit stop of one unique active target. "
                       "All other validation and transaction logic held fixed. Every rescued stop "
                       "changed only its targeted order; other orders remained identical.",
                clinical_labels_used=False)


if __name__ == "__main__":
    os.umask(0o077)
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "run", "out"):
        args.add_argument("--" + name, type=Path, required=True)
    cli = args.parse_args()
    result = analyze(cli.panel, cli.run)
    with cli.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
