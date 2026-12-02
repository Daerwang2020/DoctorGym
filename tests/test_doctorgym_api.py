"""Unit tests for the public doctorgym Python API and CLI."""

import io
import unittest
from contextlib import redirect_stdout

import doctorgym
from doctorgym.cli import main as cli_main


class DoctorGymApiTests(unittest.TestCase):
    def test_list_cases_and_tracks(self):
        cases = doctorgym.list_cases()
        ids = [c["case_id"] for c in cases]
        self.assertEqual(ids, ["routine", "missing", "repeat"])
        for c in cases:
            self.assertTrue(c["title_en"])
            self.assertTrue(c["brief_en"])

        tracks = doctorgym.list_tracks()
        self.assertGreaterEqual(len(tracks), 10)

    def test_load_leaderboard(self):
        rows = doctorgym.load_leaderboard()
        self.assertEqual(len(rows), 11)
        self.assertIn("GPT-6.1 Sol", rows[0])
        self.assertIn("4B SFT+GRPO", rows[0])

    def test_gym_like_env_all_cases_with_rule_policy(self):
        for case_id in ("routine", "missing", "repeat"):
            with doctorgym.make(case_id, max_steps=20) as env:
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
        for argv in (["demo", "--case", "routine"], ["tracks"], ["leaderboard"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            self.assertTrue(buf.getvalue().strip())


if __name__ == "__main__":
    unittest.main()
