import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from clinicalworld.runtime import Runtime, RuntimeBackend, RuntimeFault


def _concurrent_order(root, credentials):
    # Each process has its own SQLite connection and Runtime instance.
    return Runtime(root).step(*credentials, {"type": "order", "code": "HGB"}, "same-request")


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rt = Runtime(self.temp.name)

    def create(self, case="routine"):
        response = self.rt.create(case, seed=23)
        return response["episode_id"], response["token"]

    def test_release_is_driven_by_simulated_clock_and_safe_in_cached_responses(self):
        auth = self.create()
        act = {"type": "order", "code": "HGB"}
        before = self.rt.step(*auth, act, "a")
        order = before["observation"]["orders"][0]
        self.assertEqual((order["status"], order["result"]), ("pending", None))
        for forbidden in ("released_at", "observed_at", "132", "rubric"):
            self.assertNotIn(forbidden, json.dumps(before))
        with self.assertRaises(RuntimeFault):
            self.rt.step(*auth, {"type": "acknowledge", "order_id": order["order_id"]}, "early")
        self.rt.step(*auth, {"type": "advance", "minutes": 14}, "t14")
        self.assertIsNone(self.rt.observe(*auth)["orders"][0]["result"])
        self.rt.step(*auth, {"type": "advance", "minutes": 16}, "t30")
        result = self.rt.observe(*auth)["orders"][0]["result"]
        self.assertEqual((result["released_at"], result["value"]), (15, 132))
        releases = [event for event in self.rt.trace(*auth) if event["type"] == "result_released"]
        self.assertEqual([event["minute"] for event in releases], [15])
        self.assertEqual(self.rt.step(*auth, act, "a"), before)

    def test_cross_process_duplicate_submissions_only_apply_once(self):
        auth = self.create()
        with ProcessPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(_concurrent_order, self.temp.name, auth) for _ in range(4)]
            results = [future.result(timeout=30) for future in futures]
        self.assertTrue(all(result == results[0] for result in results))
        self.assertEqual(len(self.rt.observe(*auth)["orders"]), 1)
        self.assertEqual(sum(e["type"] == "order" for e in self.rt.trace(*auth)), 1)
        with self.assertRaises(RuntimeFault) as fault:
            self.rt.step(*auth, {"type": "advance", "minutes": 1}, "same-request")
        self.assertEqual(fault.exception.status, 409)

    def test_reset_isolated_fences_old_events_and_survives_reopen(self):
        a, b = self.create(), self.create("repeat")
        for auth in (a, b):
            self.rt.step(*auth, {"type": "order", "code": "HGB"}, "open")
        with self.assertRaises(RuntimeFault) as denied:
            self.rt.observe(a[0], b[1])
        self.assertEqual(denied.exception.status, 403)
        with self.assertRaises(RuntimeFault):
            self.rt.trace(b[0], a[1])
        reopened = Runtime(self.temp.name)
        self.assertEqual(reopened.observe(*a), self.rt.observe(*a))
        self.assertEqual(reopened.observe(*b), self.rt.observe(*b))
        before = self.rt.observe(*b)
        fresh = reopened.reset(*a)
        self.assertEqual(self.rt.observe(*b), before)
        with self.assertRaises(RuntimeFault) as expired:
            self.rt.step(*a, {"type": "advance", "minutes": 60}, "late")
        self.assertEqual(expired.exception.status, 410)
        auth = (fresh["episode_id"], fresh["token"])
        state = self.rt.step(*auth, {"type": "advance", "minutes": 60}, "advance")
        self.assertEqual(state["observation"]["orders"], [])
        self.assertEqual(self.rt.observe(*b)["orders"][0]["status"], "pending")

    def test_racing_resets_create_one_successor(self):
        auth = self.create()

        def reset_once():
            try:
                response = Runtime(self.temp.name).reset(*auth)
                return response["episode_id"], response["token"]
            except RuntimeFault as exc:
                return exc.status

        with ThreadPoolExecutor(max_workers=4) as pool:
            outcomes = list(pool.map(lambda _: reset_once(), range(4)))
        successors = [value for value in outcomes if isinstance(value, tuple)]
        self.assertEqual(len(successors), 1)
        self.assertEqual(outcomes.count(410), 3)
        self.assertEqual(self.rt.observe(*successors[0])["minute"], 0)

    def test_partial_failures_rollback_actions_and_replacement(self):
        auth = self.create()
        original = self.rt.observe(*auth)
        scorer = Mock(side_effect=RuntimeError("simulated failure"))
        failing = Runtime(self.temp.name, backend=replace(self.rt.backend, scorer=scorer))
        with self.assertRaises(RuntimeError):
            failing.step(*auth, {"type": "order", "code": "HGB"}, "retry")
        with self.assertRaises(RuntimeError):
            failing.reset(*auth)
        self.assertEqual(original, self.rt.observe(*auth))
        self.assertEqual(len(list(Path(self.temp.name).glob("*.sqlite3"))), 1)
        result = self.rt.step(*auth, {"type": "order", "code": "HGB"}, "retry")
        self.assertEqual(len(result["observation"]["orders"]), 1)

    def test_injected_loader_and_scorer_implement_an_independent_workflow(self):
        class ExampleCase:
            summary = {"case_id": "bench-x", "case_version": "3", "title": "Control sample",
                       "patient": "Synthetic X", "source": "test", "brief": "Request and review X.",
                       "catalog": [{"code": "X", "label": "Test X", "private_key": "oracle"}],
                       "private_expected": "oracle"}

            def match(self, code, ordered_at, occurrence):
                if (code, ordered_at, occurrence) == ("X", 0, 1):
                    return {"released_at": 9, "observed_at": 7, "value": 76, "unit": "U", "label": "Test X",
                            "source": "test", "internal_key": "oracle"}
                return None

        case = ExampleCase()
        def score(case_id, visible):
            self.assertEqual(case_id, "bench-x")
            success = bool(visible["orders"] and visible["orders"][0]["status"] == "acknowledged")
            visible["case"]["internal_scorer_comment"] = "oracle"
            return 2.5 if success else 0, success

        backend = RuntimeBackend(name="test-adapter", case_loader=lambda case_id: case,
                                 scorer=score, scorer_version="2.1")
        custom = Runtime(self.temp.name, backend=backend)
        with patch("clinicalworld.runtime.load_case", side_effect=AssertionError("unexpected built-in loader")), \
             patch("clinicalworld.runtime.evaluate", side_effect=AssertionError("unexpected built-in scorer")):
            session = custom.create("bench-x")
            auth = session["episode_id"], session["token"]
            self.assertNotIn("oracle", json.dumps(session["observation"]))
            pending = custom.step(*auth, {"type": "order", "code": "X"}, "order")
            self.assertIsNone(pending["observation"]["orders"][0]["result"])
            self.assertNotIn("released_at", json.dumps(pending))
            reopened = Runtime(self.temp.name, backend=backend)
            released = reopened.step(*auth, {"type": "advance", "minutes": 9}, "release")
            self.assertEqual(released["observation"]["orders"][0]["result"]["value"], 76)
            self.assertNotIn("oracle", json.dumps(released))
            reviewed = reopened.step(*auth, {"type": "acknowledge", "order_id": "ord-1"}, "review")
            self.assertEqual(reviewed["reward"], 2.5)
            end = reopened.step(*auth, {"type": "finish"}, "finish")
            self.assertEqual(end["info"], {"score": 2.5, "success": True})
            header = reopened.trace(*auth)[0]["details"]
            self.assertEqual((header["backend"], header["evaluator_version"]), ("test-adapter", "2.1"))
            for changed in (self.rt, Runtime(self.temp.name, backend=replace(backend, scorer_version="2.2"))):
                with self.assertRaises(RuntimeFault) as incompatible:
                    changed.observe(*auth)
                self.assertEqual(incompatible.exception.status, 409)
            fresh = reopened.reset(*auth)
            self.assertEqual(fresh["observation"], session["observation"])
            case.summary = dict(case.summary, case_version="4")
            with self.assertRaises(RuntimeFault) as changed_case:
                reopened.step(fresh["episode_id"], fresh["token"], {"type": "finish"}, "finish")
            self.assertEqual(changed_case.exception.status, 409)

    def test_legacy_episode_reopens_with_its_original_scorer(self):
        # An empty legacy fixture's score under its v1.0 scorer is zero.
        original = replace(self.rt.backend, scorer_version="1.0", scorer=lambda case_id, obs: (0.0, False))
        legacy = Runtime(self.temp.name, backend=original)
        created = legacy.create("routine", 23)
        auth = created["episode_id"], created["token"]
        path = Path(self.temp.name) / (auth[0] + ".sqlite3")
        # The v0.1 start event stored only the case_id and the seed.
        with sqlite3.connect(path) as db:
            db.execute("UPDATE events SET details=? WHERE rowid=1", (json.dumps({"case_id": "routine", "seed": 23}),))
        reopened = Runtime(self.temp.name, backend=original)
        self.assertEqual(reopened.observe(*auth)["case"]["case_id"], "routine")
        self.assertEqual(reopened.step(*auth, {"type": "finish"}, "finish")["info"]["success"], False)
        with self.assertRaises(RuntimeFault) as changed:
            Runtime(self.temp.name, backend=replace(original, scorer_version="2.0")).observe(*auth)
        self.assertEqual(changed.exception.status, 409)

    def test_out_of_range_and_invalid_inputs_do_not_mutate_state(self):
        auth = self.create()
        for action in ({"type": "advance", "minutes": True}, {"type": "advance", "minutes": -1},
                       {"type": "order", "code": "unknown"}, {"type": "note", "text": ""},
                       {"type": "finish", "score": 1}, {"type": "unsupported"}):
            with self.subTest(action=action), self.assertRaises(RuntimeFault):
                self.rt.step(*auth, action, "invalid")
        self.assertEqual(len(self.rt.trace(*auth)), 1)
        self.assertEqual(self.rt.observe(*auth)["minute"], 0)
        with self.assertRaises(RuntimeFault):
            self.rt.observe("../unknown", auth[1])
        with self.assertRaises(RuntimeFault):
            self.rt.create("routine", 2**64)
        with self.assertRaises(RuntimeFault):
            self.rt.create("unknown")

    def test_premature_notes_do_not_satisfy_documentation(self):
        auth = self.create()
        for i, act in enumerate([{"type": "note", "text": "132 g/L"},
                                 {"type": "order", "code": "HGB"},
                                 {"type": "advance", "minutes": 15},
                                 {"type": "acknowledge", "order_id": "ord-1"},
                                 {"type": "finish"}]):
            response = self.rt.step(*auth, act, str(i))
        self.assertFalse(response["info"]["success"])
        self.assertTrue(response["terminated"])
        self.assertEqual(response["observation"]["notes"][0]["acknowledged_ids"], [])
        self.assertEqual(self.rt.step(*auth, {"type": "finish"}, "4"), response)
        with self.assertRaises(RuntimeFault):
            self.rt.step(*auth, {"type": "note", "text": "132 g/L"}, "5")

    def test_twenty_replays_for_each_synthetic_case(self):
        order = {"type": "order", "code": "HGB"}
        advance = {"type": "advance", "minutes": 15}
        ack = {"type": "acknowledge", "order_id": "ord-1"}
        scenarios = {
            "routine": [order, advance, ack, {"type": "note", "text": "血红蛋白 132 g/L"}],
            "missing": [order, {"type": "note", "text": "无可用结果"}],
            "repeat": [order, advance, ack, advance, order, advance,
                       {"type": "acknowledge", "order_id": "ord-2"},
                       {"type": "note", "text": "两次回报分别为 128 和 131 g/L"}],
        }
        for case, steps in scenarios.items():
            reference = None
            for _ in range(20):
                auth = self.create(case)
                responses = [self.rt.step(*auth, step, str(i))
                             for i, step in enumerate(steps + [{"type": "finish"}])]
                self.assertTrue(responses[-1]["info"]["success"], case)
                self.assertAlmostEqual(sum(r["reward"] for r in responses), 1)
                trajectory = (responses, self.rt.trace(*auth))
                if reference is None:
                    reference = trajectory
                self.assertEqual(reference, trajectory)
