"""Verify Gymnasium navigation, screenshot observations, scoring and truncation on OpenEMR."""
import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clinicalworld.openemr_gym import ACTIONS, OpenEMRGymEnv


def verify(target, url, executable):
    native = OpenEMRGymEnv(target=target, url=url, executable=executable, max_steps=5)
    with gym.wrappers.PassiveEnvChecker(native) as env:
        home, info = env.reset(seed=42)
        assert env.observation_space.contains(home) and np.ptp(home) > 0
        assert info["ui"]["screen"] == "home" and info["steps"] == 0
        for index, screen in enumerate(("finder", "dashboard", "dashboard", "visits", "visit")):
            pixels, reward, terminated, truncated, info = env.step(index)
            success = index == ACTIONS.index("open_visit")
            assert env.observation_space.contains(pixels) and info["ui"]["screen"] == screen
            assert not info["invalid_action"] and terminated is success and not truncated
            assert reward == float(success) and info["success"] is success
            print(f"PASS {ACTIONS[index]}: {screen}, reward {reward:g}", flush=True)
        assert not np.array_equal(home, pixels) and info["steps"] == 5
        print("PASS Gymnasium RGB screenshots and five native UI actions; SOAP and Vitals earned reward 1.",
              flush=True)

        _, info = env.reset(seed=42)
        assert info["ui"]["screen"] == "home"
        for steps in range(1, 6):
            pixels, reward, terminated, truncated, info = env.step(ACTIONS.index("open_visit"))
            assert info["steps"] == steps and info["invalid_action"]
            assert reward == 0.0 and not terminated and truncated is (steps == 5)
            assert env.observation_space.contains(pixels) and info["ui"]["screen"] == "home"
        try:
            env.step(0)
        except gym.error.ResetNeeded:
            pass
        else:
            raise AssertionError("Stepping a completed episode should require a new session")
        print("PASS fresh login, invalid navigation, five-step budget and post-episode reset requirement.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("local", "demo"), default="local")
    parser.add_argument("--url", help="Seeded loopback OpenEMR URL")
    parser.add_argument("--executable", help="Chromium or Chrome executable")
    args = parser.parse_args()
    mac = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    verify(args.target, args.url, args.executable or (str(mac) if mac.is_file() else None))
