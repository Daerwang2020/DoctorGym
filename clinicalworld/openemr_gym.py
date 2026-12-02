"""Gymnasium chart navigation over a live OpenEMR browser session (openemr-gym extra)."""
import re
from io import BytesIO

import gymnasium as gym
import numpy as np
from PIL import Image

from clinicalworld.openemr_env import OpenEMREnv


ACTIONS = ("finder", "open_patient", "dashboard", "visits", "open_visit")


def screenshot_pixels(page):
    """Return the native browser viewport in the two OpenEMR Gym environments' pixel space."""
    with Image.open(BytesIO(page.screenshot())) as image:
        frame = image.convert("RGB").resize((720, 480), Image.Resampling.BILINEAR)
        return np.array(frame)


class OpenEMRGymEnv(gym.Env):
    """Find one patient and view the SOAP and Vitals forms from the specified visit.

    Observations are real browser screenshots. info['ui'] contains the observed OpenEMR
    labels and fields. Reset starts a fresh authenticated session against the same database.
    """
    metadata = {"render_modes": []}

    def __init__(self, *, target=None, url=None, patient=None, date=None, max_steps=12,
                 executable=None, headed=False):
        super().__init__()
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self.browser = OpenEMREnv(target=target, url=url, executable=executable, headed=headed)
        demo = self.browser.target["target"] == "demo"
        self.patient = patient if patient is not None else ("Belford, Phil" if demo else "DoctorGym, Casey")
        self.date = date if date is not None else ("2014-02-01" if demo else "2025-01-15")
        if not all(isinstance(s, str) and s.strip() for s in (self.patient, self.date)):
            raise ValueError("patient and date must be nonempty Finder and Visit History labels")
        self.max_steps = max_steps
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Box(0, 255, shape=(480, 720, 3), dtype=np.uint8)
        self._done = True
        self._steps = 0

    def _pixels(self):
        return screenshot_pixels(self.browser.page)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._done = True
        ui = self.browser.reset()
        pixels = self._pixels()
        self._steps = 0
        self._done = False
        return pixels, {"ui": ui, "steps": 0, "patient": self.patient, "date": self.date}

    def _parameters(self, action, ui):
        if action == "finder":
            return {"query": self.patient.split(",")[0].strip()}
        if action == "open_patient":
            matches = [row for row in ui.get("patients", ()) if row["name"] == self.patient]
            if len(matches) == 1:
                return {"patient_id": matches[0]["id"]}
        elif ui.get("patient", {}).get("name") == self.patient:
            if action in ("dashboard", "visits"):
                return {}
            matches = [row for row in ui.get("visits", ()) if row["date"] == self.date]
            if len(matches) == 1:
                return {"visit_id": matches[0]["id"]}
        return None

    def _success(self, ui):
        if (ui["screen"] != "visit" or ui.get("patient", {}).get("name") != self.patient
                or ui.get("visit", {}).get("date") != self.date):
            return False
        titles = [r["title"] for r in ui["reports"] if r["text"] and r["text"].strip()]
        return all(any(re.search(pattern, title, re.IGNORECASE) for title in titles)
                   for pattern in (r"\bSOAP\b", r"\bVitals\b"))

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Call reset() before starting another OpenEMR navigation episode")
        if not self.action_space.contains(action):
            raise ValueError("Action index is outside the navigation action space")
        name = ACTIONS[int(action)]
        ui = self.browser.observe()
        params = self._parameters(name, ui)
        if params is not None:
            ui = self.browser.step(name, **params)
        pixels = self._pixels()
        self._steps += 1
        success = self._success(ui)
        truncated = not success and self._steps >= self.max_steps
        self._done = success or truncated
        info = {"ui": ui, "steps": self._steps, "invalid_action": params is None, "success": success}
        return pixels, float(success), success, truncated, info

    def close(self):
        self._done = True
        self.browser.close()
