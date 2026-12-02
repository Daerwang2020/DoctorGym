"""Unit tests for the public doctorgym Python API, DoctorGym-Public 192-item suite, and CLI."""

import io
import unittest
from contextlib import redirect_stdout

import doctorgym
from doctorgym.cli import main as cli_main


class DoctorGymApiTests(unittest.TestCase):
    def test_list_cases_core_and_extended(self):
        core = doctorgym.list_cases(include_extended=False)
        self.assertEqual([c["case_id"] for c in core], ["routine", "missing", "repeat"])

        all_cases = doctorgym.list_cases(include_extended=True)
        self.assertEqual(len(all_cases), 12)
        for c in all_cases:
            self.assertTrue(c["title_en"])
            self.assertTrue(c["brief_en"])
            self.assertTrue(c["specialty"])

        tracks = doctorgym.list_tracks()
        self.assertGreaterEqual(len(tracks), 10)

    def test_public_inquiry_and_standing_order_suites(self):
        inquiry = doctorgym.load_inquiry_bench()
        self.assertEqual(len(inquiry), 100)
        complete = doctorgym.load_inquiry_bench("complete_chart")
        auto = doctorgym.load_inquiry_bench("autonomous_inquiry")
        self.assertEqual(len(complete), 50)
        self.assertEqual(len(auto), 50)
        self.assertEqual({r["pair_id"] for r in complete}, {r["pair_id"] for r in auto})
        self.assertEqual(sum(r["expected_initial_action"] == "order" for r in auto), 40)
        self.assertEqual(sum(r["expected_initial_action"] == "defer" for r in auto), 10)
        self.assertEqual(len({r["specialty"] for r in auto}), 6)

        panel = doctorgym.load_standing_order_panel()
        self.assertEqual(panel["version"], "doctor-review-v1")
        self.assertEqual(len(panel["cases"]), 40)
        for case in panel["cases"]:
            self.assertTrue(case["before"] and case["masked"] and case["report"])

    def test_load_leaderboard(self):
        rows = doctorgym.load_leaderboard()
        self.assertEqual(len(rows), 11)
        self.assertIn("GPT-6.1 Sol", rows[0])
        self.assertIn("4B SFT+GRPO", rows[0])

    def test_gym_like_env_all_12_cases_with_rule_policy(self):
        for entry in doctorgym.list_cases(include_extended=True):
            case_id = entry["case_id"]
            with doctorgym.make(case_id, max_steps=25) as env:
                obs, info = env.reset(seed=47)
                self.assertEqual(info["case_id"], case_id)
                self.assertTrue(info["brief_en"])
                terminated = False
                truncated = False
                while not (terminated or truncated):
                    action = doctorgym.rule_policy(obs)
                    obs, reward, terminated, truncated, info = env.step(action)
                    self.assertIsInstance(reward, float)
                self.assertTrue(terminated, f"{case_id} did not terminate")
                self.assertTrue(info.get("success"), f"{case_id} failed rule policy")

    def test_cli_demo_tracks_leaderboard(self):
        for argv in (["demo", "--case", "routine"], ["demo", "--case", "kcl_recheck"], ["tracks"], ["leaderboard"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            self.assertTrue(buf.getvalue().strip())


if __name__ == "__main__":
    unittest.main()
