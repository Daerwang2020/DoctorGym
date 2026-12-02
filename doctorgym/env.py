"""Gymnasium-style zero-dependency Python interface for DoctorGym synthetic clinical episodes."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from clinicalworld.benchmark import rule_action
from clinicalworld.evidence import list_cases as _raw_list_cases
from clinicalworld.runtime import Runtime

_REPO_ROOT = Path(__file__).resolve().parents[1]

_EN_GLOSS: Dict[str, Dict[str, str]] = {
    "routine": {
        "title_en": "Initial Lab Order and Result Acknowledgment",
        "brief_en": (
            "Order hemoglobin (HGB) during minutes 0-5, advance simulated time until "
            "the lab report posts, acknowledge the result, document the exact value "
            "and unit in a clinical note, then finish the encounter."
        ),
    },
    "missing": {
        "title_en": "Unavailable Lab Result Handling",
        "brief_en": (
            "Order hemoglobin (HGB) during minutes 0-5 and inspect the simulator "
            "feedback. Because no replayable result exists, document that HGB is "
            "unavailable without fabricating values, then finish the encounter."
        ),
    },
    "repeat": {
        "title_en": "Timed Repeat Lab Orders and Longitudinal Documentation",
        "brief_en": (
            "Order hemoglobin (HGB) during minutes 0-5 and again during minutes 30-35. "
            "Advance simulated time, acknowledge both released reports, document both "
            "values in chronological order, then finish the encounter."
        ),
    },
}


def list_cases() -> List[Dict[str, Any]]:
    """Return metadata for all credential-free executable synthetic cases."""
    cases = []
    for raw in _raw_list_cases():
        cid = raw["case_id"]
        gloss = _EN_GLOSS.get(cid, {})
        entry = dict(raw)
        entry["title_en"] = gloss.get("title_en", raw["title"])
        entry["brief_en"] = gloss.get("brief_en", raw["brief"])
        cases.append(entry)
    return cases


def list_tracks() -> List[Dict[str, Any]]:
    """Return the frozen 10-track benchmark registry from benchmark/tasks.json."""
    tasks_path = _REPO_ROOT / "benchmark" / "tasks.json"
    if not tasks_path.exists():
        return []
    return json.loads(tasks_path.read_text(encoding="utf-8")).get("tasks", [])


def load_leaderboard() -> List[Dict[str, str]]:
    """Load the frozen 10-track headline leaderboard from results/model_results.csv."""
    csv_path = _REPO_ROOT / "results" / "model_results.csv"
    if not csv_path.exists():
        return []
    with csv_path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rule_policy(observation: Dict[str, Any]) -> Dict[str, Any]:
    """Reference deterministic policy operating strictly on public observations."""
    return rule_action(observation)


class DoctorGymEnv:
    """Gymnasium-compatible clinical workflow environment backed by an isolated SQLite ledger.

    Example:
        >>> import doctorgym
        >>> with doctorgym.make("routine") as env:
        ...     obs, info = env.reset(seed=47)
        ...     obs, reward, terminated, truncated, info = env.step({"type": "order", "code": "HGB"})
    """

    def __init__(self, case_id: str = "routine", max_steps: int = 20, state_dir: Optional[str] = None):
        self.case_id = case_id
        self.max_steps = max_steps
        self._owns_dir = state_dir is None
        self._tmpdir = tempfile.TemporaryDirectory() if self._owns_dir else None
        self._root = Path(self._tmpdir.name if self._tmpdir else state_dir)
        self._runtime = Runtime(self._root)
        self._auth: Optional[Tuple[str, str]] = None
        self._step_count = 0
        self._last_obs: Optional[Dict[str, Any]] = None

    def _enrich_info(self, info: Dict[str, Any]) -> Dict[str, Any]:
        enriched = dict(info)
        gloss = _EN_GLOSS.get(self.case_id, {})
        enriched.setdefault("case_id", self.case_id)
        enriched["title_en"] = gloss.get("title_en", "")
        enriched["brief_en"] = gloss.get("brief_en", "")
        enriched["step"] = self._step_count
        enriched["max_steps"] = self.max_steps
        return enriched

    def reset(self, seed: int = 0) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Start a fresh isolated episode and return (observation, info)."""
        episode = self._runtime.create(self.case_id, seed)
        self._auth = (episode["episode_id"], episode["token"])
        self._step_count = 0
        self._last_obs = episode["observation"]
        info = self._enrich_info({"episode_id": episode["episode_id"], "seed": seed})
        return self._last_obs, info

    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """Apply one semantic clinical action and return (obs, reward, terminated, truncated, info)."""
        if self._auth is None:
            raise RuntimeError("Call env.reset() before env.step().")
        self._step_count += 1
        resp = self._runtime.step(self._auth[0], self._auth[1], action, request_id=str(self._step_count))
        self._last_obs = resp["observation"]
        terminated = bool(resp["terminated"])
        truncated = bool(resp["truncated"]) or (not terminated and self._step_count >= self.max_steps)
        info = self._enrich_info(resp.get("info", {}))
        return self._last_obs, float(resp["reward"]), terminated, truncated, info

    def close(self) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __enter__(self) -> "DoctorGymEnv":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def make(case_id: str = "routine", max_steps: int = 20, state_dir: Optional[str] = None) -> DoctorGymEnv:
    """Construct a DoctorGym environment for a credential-free synthetic case."""
    return DoctorGymEnv(case_id=case_id, max_steps=max_steps, state_dir=state_dir)
