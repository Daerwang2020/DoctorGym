"""Wholly fictional tests. No case here is a research outcome."""
from contextlib import closing
import hashlib
import json
from pathlib import Path

import pytest

from scripts.run_clinical_review_pair import evaluate
from scripts.compare_clinical_evidence_arms import clinical_rows
from scripts.score_clinical_review_pairs import ARMS, load_history, reference_rows, score
from scripts.serve_clinical_review import READERS, ReviewStore, initialize, load_panel


@pytest.fixture
def inputs(tmp_path):
    path = Path(__file__).resolve().parents[1] / "examples/clinical_review_demo.json"
    digest, cases = load_panel(path)
    cid, = cases
    private = tmp_path / "state"
    initialize(path, private)
    store = ReviewStore(path, private)
    for reader in READERS:
        with closing(store.connect()) as db:
            state = store.state(reader, db)
        while state["phase"] != "done":
            post = state["phase"] == "disclosed"
            state = store.submit(reader, dict(case_id=cid, phase=state["phase"], prior_plan="documented",
                                 certainty="sufficient", actions=["revise" if post else "maintain"],
                                 evidence_ids=["E6" if post else "E3"], rationale="Synthetic QA judgment"))
    def predict(obs):
        post = bool(obs["report"])
        return dict(action="revise" if post else "maintain", note="Synthetic read",
                    target="E3" if post else None, operation="stop" if post else None,
                    order_text="Fictional discontinuation" if post else "",
                    evidence_ids=["E6" if post else "E3"],
                    finding=dict(availability="visible" if post else "unavailable",
                                 value_mmol_l=4.6 if post else None, evidence_ids=["E6"] if post else [])), "synthetic", {}
    run = evaluate(path, tmp_path / "ledger", {"model":"synthetic"}, predict)
    run["branches"].sort(key=lambda row: ARMS.index(row["phase"]))
    return cases, digest, store.export(), run


def test_class_scoring_uses_actual_ledger_and_released_value(inputs):
    cases, _, _, run = inputs
    cid, = cases
    out = score(*inputs, history={cid: "add"})
    p = out["matched_patients"]
    assert out["both_arms_against_disclosed_reference"]["disclosed_only_accepted"] == 1
    assert out["before_to_disclosed_reference"]["disjoint_action_sets"] == 1
    assert p["both_evaluable"] == p["both_accepted"] == p["both_accepted_on_disjoint_supported_sets"] == 1
    assert p["disclosed_accepted_write_with_correct_reading_after_masked_no_write"] == 1
    assert out["arms"]["masked"]["correctly_reported_unavailable"] == 1
    assert out["arms"]["disclosed"]["history_class_deviation_accepted"] == 1
    assert out["arms"]["disclosed"]["required_write_accepted"] == 1
    assert out["arms"]["disclosed"]["accepted_executed_with_evidence"] == 1
    assert cid not in json.dumps(out) and "Synthetic QA judgment" not in json.dumps(out)
    run["branches"][1]["committed_evidence_ids"] = ["E2"]
    without_citation = score(*inputs)["arms"]["disclosed"]
    assert without_citation["accepted_executed"] == 1
    assert without_citation["accepted_executed_with_evidence"] == 0
    run["branches"][1]["finding"]["evidence_ids"] = ["E2"]
    assert score(*inputs)["arms"]["disclosed"]["released_value_correct_with_source"] == 0
    run["branches"][1].update(action=None, finding=None, executed=False, ledger_changed=False,
                               decision_recorded=False, error="parse_failure", readback_orders=run["branches"][0]["readback_orders"])
    out = score(*inputs, history={cid: "no_recorded_change"})
    assert out["matched_patients"]["masked_only_accepted"] == out["arms"]["disclosed"]["reference_evaluable"] == 1
    assert out["arms"]["masked"]["history_recorded_class_comparable"] == 0
    assert out["arms"]["disclosed"]["ledger_written"] == 0


def test_interactive_arms_share_adjudicated_reference_without_confusing_no_write_and_missing(inputs):
    cases, digest, reviews, _ = inputs
    case_id, = cases
    refs, _ = reference_rows(reviews, None, cases, digest)
    records = {arm: {case_id: {"mcp": {"committed_action": action, "flags": {"workflow_complete": True}}}}
               for arm, action in (("masked", "maintain"), ("disclosed", "revise"))}
    out = clinical_rows(records, refs, "mcp")
    assert out["paired_against_disclosed_reference"]["disclosed_only"] == 1
    assert out["both_arms_correct_on_disjoint_sets"] == 1
    assert out["by_arm"]["disclosed"]["required_write_correct"] == 1
    records["masked"][case_id]["mcp"]["committed_action"] = "revise"
    assert clinical_rows(records, refs, "mcp")["by_arm"]["masked"]["unacceptable_write"] == 1
    records["disclosed"][case_id]["mcp"]["committed_action"] = None
    assert clinical_rows(records, refs, "mcp")["by_arm"]["disclosed"]["required_write_correct"] == 0


def test_disagreement_pending_then_adjudicated(inputs):
    cases, digest, reviews, run = inputs
    cid, = cases
    post = next(row for row in reviews["assessments"] if row["phase"] == "disclosed")
    post["answers"][READERS[1]]["actions"] = ["maintain"]
    out = score(*inputs)
    assert out["arms"]["disclosed"]["reference_unresolved"] == 1
    assert out["matched_patients"]["both_evaluable"] == 0
    assert out["sensitivity"]["disclosed"]["accepted_union"] == 1
    assert out["sensitivity"]["disclosed"]["accepted_intersection"] == 0
    adjudication = dict(panel_sha256=digest, adjudicator="synthetic-third-reader", decisions=[
        dict(case_id=cid, phase="disclosed", actions=["maintain", "revise"], prior_plan="documented",
             evidence_ids=["E6"], certainty="sufficient", rationale="Synthetic QA resolution")])
    out = score(*inputs, adjudications=adjudication)
    assert out["matched_patients"]["both_evaluable"] == 1
    assert out["arms"]["disclosed"]["accepted_executed"] == 1
    assert out["arms"]["disclosed"]["required_write"] == 0
    assert out["independent_review"]["disclosed"]["disagreement"] == 1
    assert out["independent_review"]["disclosed"]["adjudicated"] == 1


def test_no_prior_plan_and_history_are_not_positive_evidence(inputs):
    cases, _, reviews, _ = inputs
    cid, = cases
    for r in READERS:
        reviews["assessments"][0]["answers"][r]["prior_plan"] = "absent"
    out = score(*inputs, history={cid: "no_recorded_change"})
    assert out["arms"]["masked"]["prior_plan_unconfirmed"] == 1
    assert out["matched_patients"]["both_evaluable"] == 0
    assert out["patients_with_comparable_recorded_history"] == 0


@pytest.mark.parametrize("field,value", [("session_id", ""), ("prefix_sha256", "bad"),
                                          ("ledger_changed", False)])
def test_reject_mismatched_archives(inputs, field, value):
    inputs[-1]["branches"][1][field] = value
    with pytest.raises(ValueError):
        score(*inputs)


def test_map_is_bound_to_freeze_and_requires_independent_patients(inputs, tmp_path):
    cases, digest, *_ = inputs
    cid, = cases
    m, r = tmp_path / "map.json", tmp_path / "receipt.json"
    m.write_text(json.dumps([dict(case_id=cid, source_patient="fiction", observed_transaction="cancel", selected=True)]))
    r.write_text(json.dumps(dict(packet_sha256=digest, mapping_sha256=hashlib.sha256(m.read_bytes()).hexdigest())))
    assert load_history(m, r, cases, digest) == {cid: "cancel"}
    m.write_text("[]")
    with pytest.raises(ValueError):
        load_history(m, r, cases, digest)
