from scripts.audit_clinical_review_channels import classify


CASE = {"report": [{"id": "R", "label": "血钾", "value": "4.2 mmol/L"}]}
NOTE = {"note": "本次血钾 4.2 mmol/L", "source": "R", "value_mmol_l": 4.2, "plan": "revise"}


def outcome(note, decision, events, delivered=True, changed=False):
    return classify(CASE, {"report_observation_delivered": delivered, "report_opened": "open_report" in events,
                           "finished": "finish" in events}, note, decision, changed, events)


def test_note_promising_revision_without_transaction_is_counted_separately_from_maintenance():
    events = ["open_report", "sign_note", "finish"]
    flags, stage, _, _ = outcome(NOTE, None, events)
    assert flags["correct_sourced_note_plans_change_but_no_write"]
    assert flags["correct_sourced_note_and_literal_with_unit"]
    assert not flags["workflow_complete"] and stage == "correct_sourced_note_no_order_decision"
    maintained = dict(NOTE, plan="maintain")
    flags, _, _, _ = outcome(maintained, {"action": "maintain"}, ["open_report", "sign_note", "commit_order", "finish"])
    assert flags["correct_sourced_note_no_change"] and flags["workflow_complete"]
    assert not flags["correct_sourced_note_plans_change_but_no_write"]


def test_opening_on_last_turn_does_not_establish_reading_and_no_note_is_not_a_wrong_read():
    flags, stage, _, _ = outcome(None, None, ["open_report"], delivered=False)
    assert flags["report_opened"] and not flags["report_delivered"] and stage == "report_not_delivered"
    flags, stage, _, _ = outcome(None, None, ["open_report", "finish"])
    assert stage == "report_delivered_no_signed_note" and not flags["incorrect_value_after_report"]
    flags, stage, _, _ = outcome(dict(NOTE, value_mmol_l=3.2), None, ["open_report", "sign_note"])
    assert stage == "incorrect_numeric_finding" and flags["incorrect_value_after_report"]
    flags, stage, _, _ = outcome(NOTE, None, ["sign_note", "open_report"])
    assert stage == "note_signed_before_opening_report" and not flags["correct_sourced_note"]
