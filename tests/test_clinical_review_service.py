import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from threading import Thread
from http.server import ThreadingHTTPServer

import pytest

from scripts.serve_clinical_review import Conflict, PHASES, READERS, ReviewHandler, ReviewStore, initialize


@pytest.fixture
def setup(tmp_path):
    case = dict(case_id="c1", before=[dict(id="B", label="baseline", value="baseline-only")],
                masked=[dict(id="M", label="history", value="history-only")],
                report=[dict(id="R", label="report", value="disclosed-only")])
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps(dict(version="doctor-review-v1", cases=[case, dict(case, case_id="c2")])))
    state_dir = tmp_path / "private"
    initialize(panel, state_dir)
    return ReviewStore(panel, state_dir), state_dir, panel


def current(store, reader):
    with closing(store.connect()) as db:
        return store.state(reader, db)


def score(state, **overrides):
    return dict(dict(case_id=state["case_id"], phase=state["phase"], actions=["maintain"],
                     certainty="sufficient", rationale="Read the available record", prior_plan="documented",
                     evidence_ids=["B"]), **overrides)


def test_progress_and_privacy(setup):
    store, state_dir, _ = setup
    reader, other = READERS
    assert all(store.authenticate((state_dir / (r + ".token")).read_text().strip()) == r for r in READERS)
    assert store.authenticate("x" * 44) is None
    state = current(store, reader)
    with pytest.raises(ValueError):
        store.submit(reader, score(state, evidence_ids=["R"]))
    with pytest.raises(ValueError):
        store.submit(reader, score(state, actions=[]))
    for phase in PHASES:
        for step in range(2):
            assert state["phase"] == phase
            assert bool(state["report"]) == (phase == "disclosed")
            assert bool(state["masked"]) == (phase != "before")
            if phase != "disclosed":
                assert "disclosed-only" not in json.dumps(state)
            data = score(state)
            state = store.submit(reader, data)
            assert store.submit(reader, data) == state
            with pytest.raises(Conflict):
                store.submit(reader, dict(data, rationale="Different judgment"))
            assert current(store, other)["completed"] == 0
    assert state == dict(phase="done", case_id=None, completed=6, total=6, before=[], masked=[], report=[])
    out = store.export()
    assert not out["complete"] and out["submitted"][reader] == 6
    while current(store, other)["phase"] != "done":
        state = current(store, other)
        actions = ["revise"] if state["case_id"] == "c2" and state["phase"] == "disclosed" else ["maintain"]
        store.submit(other, score(state, actions=actions, rationale="Independent second review"))
    out = store.export()
    assert out["complete"]
    assert out["phase_counts"]["disclosed"]["structured_disagree"] == 1
    assert out["phase_counts"]["disclosed"]["actions_agree"] == 1
    assert out["phase_counts"]["before"]["structured_agree"] == 2
    assert sum(row["structured_agreement"] is False for row in out["assessments"]) == 1


def test_concurrent_retry_and_version_lock(setup):
    store, state_dir, panel = setup
    reader = READERS[0]
    data = score(current(store, reader), actions=[], evidence_ids=[], certainty="uncertain")
    with ThreadPoolExecutor(2) as executor:
        replies = list(executor.map(lambda _: store.submit(reader, data), range(2)))
    assert replies[0] == replies[1] and replies[0]["completed"] == 1
    reopened = ReviewStore(panel, state_dir)
    assert reopened.submit(reader, data) == replies[0]
    with pytest.raises(Conflict):
        reopened.submit(reader, dict(data, rationale="Different after reload"))
    panel.write_text(panel.read_text() + "\n")
    with pytest.raises(ValueError, match="Panel or review protocol changed"):
        ReviewStore(panel, state_dir)


def test_http_authorization_and_no_export(setup):
    store, state_dir, _ = setup
    with ThreadingHTTPServer(("127.0.0.1", 0), ReviewHandler) as server:
        server.store = store
        server.page = b"<html>example</html>"
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            root = "http://127.0.0.1:" + str(server.server_port)
            local_http = build_opener(ProxyHandler({}))
            headers = {"Authorization": "Bearer " + (state_dir / "reviewer-1.token").read_text().strip()}
            for route, status in (("/api/state", 401), ("/api/export", 404), ("/api/state?token=foo", 404)):
                with pytest.raises(HTTPError) as err:
                    local_http.open(root + route, timeout=3)
                assert err.value.code == status
            with local_http.open(Request(root + "/api/state", headers=headers), timeout=3) as response:
                state = json.load(response)
                assert response.headers["Cache-Control"] == "no-store"
            headers["Content-Type"] = "application/json"
            request = Request(root + "/api/score", data=json.dumps(score(state)).encode(), headers=headers)
            with local_http.open(request, timeout=3) as response:
                assert json.load(response)["completed"] == 1
        finally:
            server.shutdown()
            worker.join(timeout=3)
