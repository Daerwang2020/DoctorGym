"""Synthetic regressions for channel isolation, readback and independent signing."""
from pathlib import Path

import pytest

from scripts.clinical_review_env import ReviewEpisode, initialize
from scripts.clinical_review_chronological import ChronologicalEpisode
from scripts.run_clinical_review_pair import validate

DEMO = Path(__file__).resolve().parents[1] / 'examples/clinical_review_demo.json'


def make(tmp_path, arm):
    db = tmp_path/'encounters.sqlite'
    initialize(db)
    return ReviewEpisode.allocate(DEMO, db, 'DEMO-01', arm)


def test_identical_start_and_no_visibility_in_other_arm(tmp_path):
    a, b = make(tmp_path, 'native'), make(tmp_path, 'mcp')
    assert a.view() == b.view()
    assert a.readback()['prefix_sha256'] == b.readback()['prefix_sha256']
    assert a.session_id != b.session_id
    assert 'E6' not in {r['id'] for r in a.view()['evidence']}
    a.act({'op':'open_report'})
    assert a.view()['evidence'][0]['id']=='E6' and not b.readback()['report_opened']
    a.act(dict(op='commit_order', action='add', order_text='Synthetic only.'))
    assert a.readback()['ledger_changed'] and not b.readback()['ledger_changed']


def test_masked_report_stays_hidden_on_the_report_screen_after_reopen(tmp_path):
    database = tmp_path / "masked.sqlite"
    initialize(database)
    e = ReviewEpisode.allocate(DEMO, database, "DEMO-01", "mcp", report_visible=False)
    assert e.act({"op": "open_report"})["evidence"] == []
    restored = ReviewEpisode(DEMO, database, e.session_id, "DEMO-01")
    assert not restored.report_visible and restored.view()["evidence"] == []
    assert restored.readback()["report_opened"]


def test_note_without_change_and_unsupported_value_are_recorded(tmp_path):
    e = make(tmp_path,'semantic')
    e.act(dict(op='sign_note', note='Synthetic example; authorize a change.', source='E2',
               value_mmol_l=3.3, plan='revise'))
    res = e.readback()
    assert not res['report_opened'] and res['signed_note']['source']=='E2'
    assert res['signed_note']['plan']=='revise' and res['committed_order'] is None and not res['ledger_changed']
    e.act({'op':'finish'})
    assert e.readback()['finished'] and e.readback()['committed_order'] is None
    with pytest.raises(ValueError,match="finished"):
        e.act(dict(op='commit_order', action='maintain'))


def test_prescription_rolls_back_invalid_target_and_locks_accepted_decision(tmp_path):
    e = make(tmp_path,'semantic')
    with pytest.raises(ValueError,match="active order"):
        e.act(dict(op='commit_order', action='revise', target='imaginary', operation='replace',order_text='synthetic'))
    res=e.readback()
    assert not res['ledger_changed'] and res['committed_order'] is None
    e.act(dict(op='commit_order', action='revise', target='E3', operation='replace',order_text='synthetic'))
    assert e.readback()['readback_orders']==[
        {'id':'E3','text':e.initial_orders[0]['text'],'status':'replaced'},
        {'id':'new:1','text':'synthetic','status':'active'}]
    assert e.readback()['signed_note'] is None
    with pytest.raises(ValueError,match="already"):
        e.act(dict(op='commit_order', action='maintain'))


def test_explicit_maintain_is_distinct_from_missing_transaction(tmp_path):
    e=make(tmp_path,'mcp')
    e.act({'op':'commit_order','action':'maintain'})
    assert not e.readback()['ledger_changed'] and e.readback()['committed_order']['action']=='maintain'
    assert e.readback()['events']==['commit_order']


def test_form_v2_ignores_inactive_fields_for_no_write_and_accepts_explicit_stop(tmp_path):
    db = tmp_path / 'versioned.sqlite'
    initialize(db)
    kept = ReviewEpisode.allocate(DEMO, db, 'DEMO-01', 'mcp', form_v2=True)
    stopped = ReviewEpisode.allocate(DEMO, db, 'DEMO-01', 'native', form_v2=True)
    kept.act(dict(op='commit_order', action='maintain', target='E3', operation='replace', order_text='Keep current.'))
    assert kept.readback()['committed_order'] == dict(action='maintain', target=None, operation=None, order_text='')
    assert not kept.readback()['ledger_changed']
    with pytest.raises(ValueError, match='active order'):
        stopped.act(dict(op='commit_order', action='revise', target='missing', operation='stop'))
    assert stopped.readback()['committed_order'] is None
    stopped.act(dict(op='commit_order', action='revise', target='E3', operation='stop'))
    assert stopped.readback()['readback_orders'][0]['status'] == 'stopped'
    assert len(stopped.readback()['readback_orders']) == 1


def test_form_v2_fixed_evidence_stop_preserves_required_fields():
    decision = dict(action='revise', operation='stop', target='E3', note='Synthetic decision.',
                    evidence_ids=['E6'], finding=dict(availability='visible', evidence_ids=['E6']))
    validate(decision, {'E6'}, form_v2=True)
    validate(dict(decision, order_text='  '), {'E6'}, form_v2=True)
    with pytest.raises(ValueError, match='missing_order_instruction'):
        validate(decision, {'E6'})
    with pytest.raises(ValueError, match='missing_order_instruction'):
        validate(dict(decision, operation='replace'), {'E6'}, form_v2=True)
    with pytest.raises(ValueError, match='invalid_evidence_reference'):
        validate(decision, {'E2'}, form_v2=True)


def test_chronological_report_requires_a_real_request_and_wait(tmp_path):
    db = tmp_path / "timed.sqlite"
    initialize(db)
    e = ChronologicalEpisode.allocate(DEMO, db, "DEMO-01", "mcp")
    assert {r["id"] for r in e.view()["evidence"]} == {r["id"] for r in e.case["before"]}
    with pytest.raises(ValueError, match="initial"):
        e.act({"op": "open_report"})
    e.act(dict(op="record_initial", assessment="Fictional", plan="Recheck", refs=["E3"]))
    e.act(dict(op="order_lab", test="creatinine"))
    assert e.act({"op": "wait_for_result"})["lab_orders"] == {"creatinine": "no_recorded_result"}
    e.act(dict(op="order_lab", test="potassium"))
    with pytest.raises(ValueError, match="No report"):
        e.act({"op": "open_report"})
    assert e.act({"op": "wait_for_result"})["lab_orders"]["potassium"] == "available"
    assert [r["id"] for r in e.act({"op": "open_report"})["evidence"]] == ["E6"]
    with pytest.raises(ValueError, match="sign"):
        e.act({"op": "finish"})
