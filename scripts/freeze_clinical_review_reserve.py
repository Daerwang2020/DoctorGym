"""Freeze the preserved review reserve without changing the original patient panel."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .run_clinical_review_pair import starting_orders
    from .score_clinical_review_pairs import load_history, potassium_reference
    from .serve_clinical_review import encoded, load_panel
else:
    from run_clinical_review_pair import starting_orders
    from score_clinical_review_pairs import load_history, potassium_reference
    from serve_clinical_review import encoded, load_panel


def freeze(source, destination):
    original = source / "panel.json"
    original_mapping = source / "mapping.private.json"
    original_receipt = source / "receipt.json"
    primary_digest, primary = load_panel(original)
    reserve_digest, reserve = load_panel(source / "reserve.private.json")
    load_history(original_mapping, original_receipt, primary, primary_digest)
    rows = json.loads(original_mapping.read_bytes())
    receipt = json.loads(original_receipt.read_bytes())
    if (set(primary) & set(reserve) or len(reserve) != receipt["reserve"]
            or len(rows) != len(primary) + len(reserve)
            or {r["case_id"] for r in rows if r["selected"] is False} != set(reserve)
            or len({r["source_patient"] for r in rows}) != len(rows)
            or {r["split"] for r in rows} != {receipt["registered_stage"]}):
        raise ValueError("Reserve does not match the original independent patient split")

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError("Use a new versioned output directory")
    with TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "freeze"
        stage.mkdir(mode=0o700)
        scopes = {"reserve_only": reserve, "combined": {**primary, **reserve}}
        summary = {"protocol": "clinical-review-reserve-freeze-v1", "primary_sha256": primary_digest,
                   "original_reserve_sha256": reserve_digest, "primary_patients": len(primary),
                   "patient_overlap": 0, "registered_stage": receipt["registered_stage"],
                   "historical_records_are_clinical_labels": False, "scopes": {}}
        for scope, cases in scopes.items():
            target = stage / scope
            target.mkdir(mode=0o700)
            panel_path = target / "panel.json"
            panel_path.write_bytes(encoded(dict(version="doctor-review-v1", cases=[cases[k] for k in sorted(cases)])) + b"\n")
            digest, _ = load_panel(panel_path)
            mapping = target / "mapping.private.json"
            mapping.write_bytes(encoded([dict(r, selected=True) for r in rows if r["case_id"] in cases]) + b"\n")
            (target / "receipt.json").write_bytes(encoded(dict(packet_sha256=digest,
                mapping_sha256=sha256(mapping.read_bytes()).hexdigest())) + b"\n")
            labels = load_history(mapping, target / "receipt.json", cases, digest)
            by_value = defaultdict(set)
            for cid, case in cases.items():
                starting_orders(case)
                reference = potassium_reference(case)
                if reference is None:
                    raise ValueError("The preserved report has no unique verifiable value")
                by_value[reference[1]].add(labels[cid])
            summary["scopes"][scope] = dict(patients=len(cases), panel_sha256=digest,
                historical_transactions=dict(Counter(labels.values())),
                exact_value_groups_with_both_recorded_change_and_no_change=sum(
                    "no_recorded_change" in found and len(found)>1 for found in by_value.values()))
        (stage / "aggregate.json").write_bytes(encoded(summary) + b"\n")
        stage.rename(destination)
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze(args.source, args.out), ensure_ascii=False))
