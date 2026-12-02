from hashlib import sha256
from io import BytesIO
import json
import sqlite3

import pytest

from scripts import run_clinical_review_pair as pair


CONTRACT = dict(model="fixture", snapshot="fixture-v1", seed=47, max_tokens=512,
                model_calls_budget_per_arm=1)


def decision(visible, action):
    return dict(action=action, finding=dict(availability="visible" if visible else "unavailable",
                value_mmol_l=4.6 if visible else None, evidence_ids=["E6"] if visible else []),
                evidence_ids=["E6"] if visible else ["E3"], note="Fictional test decision.",
                target="E3" if action == "revise" else None, operation="replace" if action == "revise" else None,
                order_text="Fictional replacement order." if action in {"add", "revise"} else "")


def test_arms_differ_only_by_report_and_commit_independent_orders(tmp_path):
    calls = []

    def model(obs):
        calls.append(obs)
        flag = bool(obs["report"])
        return decision(flag, "revise" if flag else "maintain"), "fixture", {"completion_tokens": 35}

    result = pair.evaluate(pair.DEMO, tmp_path, CONTRACT, model)
    assert result["panel_sha256"] == sha256(pair.DEMO.read_bytes()).hexdigest()
    assert len(calls) == 2
    assert {k: v for k, v in calls[0].items() if k != "report"} == {
        k: v for k, v in calls[1].items() if k != "report"}
    branches = {b["phase"]: b for b in result["branches"]}
    masked, disclosed = branches["masked"], branches["disclosed"]
    assert masked["session_id"] != disclosed["session_id"]
    assert masked["prefix_sha256"] == disclosed["prefix_sha256"]
    assert masked["observation_sha256"] != disclosed["observation_sha256"]
    assert masked["available_evidence_ids"] + ["E6"] == disclosed["available_evidence_ids"]
    assert all(b["executed"] and b["decision_recorded"] and not b["error"] for b in branches.values())
    assert not masked["ledger_changed"] and disclosed["ledger_changed"]
    assert [(o["id"], o["status"]) for o in disclosed["readback_orders"]] == [
        ("E3", "replaced"), ("new:1", "active")]
    assert masked["readback_orders"][0]["status"] == "active"
    assert disclosed["finding"]["value_mmol_l"] == 4.6
    assert disclosed["committed_evidence_ids"] == ["E6"]
    assert json.loads((tmp_path / "paired-branches.private.json").read_bytes()) == result
    assert pair.evaluate(pair.DEMO, tmp_path, CONTRACT, lambda _: pytest.fail("duplicate inference")) == result
    with pytest.raises(ValueError, match="different panel, model, budget"):
        pair.evaluate(pair.DEMO, tmp_path, dict(CONTRACT, seed=99), model)


def test_hidden_citation_and_nonexistent_order_are_logged_without_mutation(tmp_path):
    def model(obs):
        result = decision(True, "revise")
        result["target"] = "absent"
        return result, "fixture", {}

    results = pair.evaluate(pair.DEMO, tmp_path, CONTRACT, model)["branches"]
    assert len(results) == 2
    for row in results:
        assert not row["executed"] and not row["decision_recorded"] and not row["ledger_changed"]
        assert row["readback_orders"][0]["status"] == "active" and len(row["readback_orders"]) == 1
    branches = {r["phase"]: r for r in results}
    assert branches["masked"]["error"] == "invalid_evidence_reference"
    assert branches["masked"]["finding"] is None
    assert branches["disclosed"]["error"] == "unknown_or_inactive_order"


def test_multiple_preexisting_orders_cannot_modify_unselected_target(tmp_path):
    panel = json.loads(pair.DEMO.read_bytes())
    panel["cases"][0]["before"].extend([
        dict(id="B3", label="初评时在用医嘱", value="Fictional regimen A"),
        dict(id="B4", label="初评时在用医嘱", value="Fictional regimen B")])
    panel_path = tmp_path / "synthetic-multiple.json"
    panel_path.write_text(json.dumps(panel))

    def model(obs):
        plan = decision(bool(obs["report"]), "revise")
        plan.update(target="B4", operation="stop")
        return plan, "fixture", {}

    for row in pair.evaluate(panel_path, tmp_path / "run", CONTRACT, model)["branches"]:
        assert row["executed"] and row["ledger_changed"]
        assert {o["id"]: o["status"] for o in row["readback_orders"]} == {
            "B3": "active", "B4": "stopped", "E3": "active"}


@pytest.mark.parametrize("action,operation,active,executed,changed", [
    ("defer", None, 1, True, False), ("revise", "stop", 0, True, True),
    ("add", None, 2, True, True), ("other", None, 1, False, False)])
def test_decisions_distinguished_from_order_changes(tmp_path, action, operation, active, executed, changed):
    def model(obs):
        result = decision(bool(obs["report"]), action)
        result["operation"] = operation
        return result, "fixture", {}

    result = pair.evaluate(pair.DEMO, tmp_path, CONTRACT, model)
    for row in result["branches"]:
        assert row["executed"] == executed and row["ledger_changed"] == changed
        assert sum(order["status"] == "active" for order in row["readback_orders"]) == active
    with sqlite3.connect(tmp_path / "paired-ledger.private.sqlite") as db:
        assert db.execute("select count(*) from decisions").fetchone()[0] == 2 * executed


@pytest.mark.parametrize("url", ["https://example.org", "http://127.0.0.1:8000/forward",
                                 "http://127.0.0.1:8500@remote.example"])
def test_endpoint_only_on_numeric_loopback(url):
    with pytest.raises(ValueError, match="numeric loopback"):
        pair.local_predictor(url, "test", 100, 9, "fixture-v1")


def test_local_serving_contract_stateless_same_model_and_budget(monkeypatch):
    requests = []
    reply = dict(model="fixture", choices=[dict(finish_reason="stop", message=dict(content="{}"))])

    class LocalEndpoint:
        def open(self, req, timeout):
            assert req.full_url == "http://127.0.0.1:1234/v1/chat/completions"
            requests.append(json.loads(req.data))
            return BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(pair.request, "build_opener", lambda *_: LocalEndpoint())
    predict = pair.local_predictor("http://127.0.0.1:1234", "fixture", 512, 47, "fixture-v1")
    case = json.loads(pair.DEMO.read_bytes())["cases"][0]
    for phase in pair.PHASES:
        obs, _ = pair.observation(case, phase)
        assert predict(obs) == ({}, "fixture", None)
    for request in requests:
        assert request["max_tokens"] == 512 and request["seed"] == 47 and request["temperature"] == 0
        assert [msg["role"] for msg in request["messages"]] == ["system", "user"]
        assert request["messages"][0]["content"] == pair.INSTRUCTION
    assert "E6" not in requests[0]["messages"][1]["content"] and "E6" in requests[1]["messages"][1]["content"]
    reply["model"] = "other"
    with pytest.raises(ValueError, match="unexpected_model"):
        predict({})
    reply["model"] = "fixture"
    reply["choices"][0]["finish_reason"] = "length"
    with pytest.raises(ValueError, match="truncated"):
        predict({})
    reply["choices"] = None
    with pytest.raises(ValueError, match="invalid_endpoint_response"):
        predict({})
