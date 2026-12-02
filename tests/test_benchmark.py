import json
import subprocess
import sys
import tempfile
import unittest

from clinicalworld.benchmark import rule_action, run_benchmark
from clinicalworld.runtime import Runtime


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.runtime = Runtime(self.temp.name)

    def test_public_instruction_and_observed_value_drive_rule(self):
        observation = {"case": {"brief": "在第 10–15 分钟开立教学检查。",
                                "catalog": [{"code": "ZZ", "label": "教学检查"}]},
                       "minute": 8, "orders": [], "notes": []}
        self.assertEqual(rule_action(observation), {"type": "advance", "minutes": 2})
        observation["minute"] = 10
        self.assertEqual(rule_action(observation), {"type": "order", "code": "ZZ"})
        observation["orders"] = [{"code": "ZZ", "order_id": "my-order", "status": "pending", "result": None}]
        self.assertEqual(rule_action(observation), {"type": "advance", "minutes": 5})
        order = observation["orders"][0]
        order.update(status="available", result={"label": "教学检查", "value": 76, "unit": "demo"})
        self.assertEqual(rule_action(observation), {"type": "acknowledge", "order_id": "my-order"})
        order["status"] = "acknowledged"
        note = rule_action(observation)
        self.assertEqual(note, {"type": "note", "text": "教学检查 76 demo"})
        observation["notes"] = [{"text": note["text"]}]
        self.assertEqual(rule_action(observation), {"type": "finish"})

    def test_budget_exhaustion_counts_as_failure(self):
        result = run_benchmark(self.runtime, ["routine"], ["rule"], max_steps=1)
        row = result["trials"][0]
        self.assertEqual(row["outcome"], "budget_exhausted")
        self.assertFalse(row["success"])
        self.assertEqual(row["steps"], 1)
        self.assertEqual(result["summary"]["rule"]["budget_exhausted"], 1)

    def test_paired_seeds_and_budgets_have_reproducible_trajectories(self):
        def run():
            return run_benchmark(self.runtime, repeats=2, seed=9, max_steps=20)
        first, second = run(), run()
        self.assertEqual(first["summary"]["rule"]["successes"], 6)
        self.assertEqual(len(first["trials"]), 12)
        first_digests = [r["trajectory_sha256"] for r in first["trials"]]
        self.assertEqual(first_digests, [r["trajectory_sha256"] for r in second["trials"]])
        rule_rows = [(r["case_id"], r["seed"]) for r in first["trials"] if r["policy"] == "rule"]
        random_rows = [(r["case_id"], r["seed"]) for r in first["trials"] if r["policy"] == "random"]
        self.assertEqual(rule_rows, random_rows)
        self.assertTrue(all(r["steps"] <= 20 for r in first["trials"]))
        for key in ("episode_id", "token", "rubric"):
            self.assertNotIn(key, json.dumps(first))

    def test_invalid_configuration_rejected_before_running(self):
        for parameters in ({"repeats": 0}, {"max_steps": -1}, {"case_ids": []}, {"policies": ["fake"]},
                           {"repeats": 2, "seed": 2**63 - 1}):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                run_benchmark(self.runtime, **parameters)

    def test_cli_emits_machine_readable_report(self):
        command = [sys.executable, "-m", "clinicalworld.benchmark", "--policy", "rule",
                   "--case", "missing", "--repeats", "2", "--seed", "4"]
        output = subprocess.run(command, check=True, capture_output=True, text=True)
        report = json.loads(output.stdout)
        self.assertEqual(report["summary"]["rule"]["successes"], 2)
        self.assertEqual([r["seed"] for r in report["trials"]], [4, 5])
