"""Gymnasium-style zero-dependency Python interface for DoctorGym synthetic clinical episodes."""

from __future__ import annotations

import csv
import json
import re
import tempfile
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from clinicalworld.benchmark import rule_action as _core_rule_action
from clinicalworld.evidence import SyntheticCase, list_cases as _core_list_cases
from clinicalworld.runtime import Runtime, RuntimeBackend

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PUBLIC_CASES_DIR = Path(__file__).with_name("public_cases")

_EN_GLOSS: Dict[str, Dict[str, str]] = {
    "routine": {
        "specialty": "General Medicine",
        "title_en": "Initial Lab Order and Result Acknowledgment",
        "brief_en": (
            "Order hemoglobin (HGB) during minutes 0-5, advance simulated time until "
            "the lab report posts, acknowledge the result, document the exact value "
            "and unit in a clinical note, then finish the encounter."
        ),
    },
    "missing": {
        "specialty": "General Medicine",
        "title_en": "Unavailable Lab Result Handling",
        "brief_en": (
            "Order hemoglobin (HGB) during minutes 0-5 and inspect the simulator "
            "feedback. Because no replayable result exists, document that HGB is "
            "unavailable without fabricating values, then finish the encounter."
        ),
    },
    "repeat": {
        "specialty": "General Medicine",
        "title_en": "Timed Repeat Lab Orders and Longitudinal Documentation",
        "brief_en": (
            "Order hemoglobin (HGB) during minutes 0-5 and again during minutes 30-35. "
            "Advance simulated time, acknowledge both released reports, document both "
            "values in chronological order, then finish the encounter."
        ),
    },
}

_EN_MISSING_TERMS = (
    "unavailable", "not available", "no result", "no replayable result", "missing",
    "无可用结果", "无可回放结果", "无结果", "结果缺失", "结果不可用",
)
_EN_WINDOW = re.compile(r"minutes?\s*(\d+)\s*[–—-]\s*(\d+)", re.IGNORECASE)


def _public_case_ids() -> List[str]:
    if not _PUBLIC_CASES_DIR.exists():
        return []
    return sorted(
        p.stem for p in _PUBLIC_CASES_DIR.glob("*.json") if not p.name.startswith(".")
    )


@lru_cache(maxsize=64)
def _load_public_case(case_id: str) -> SyntheticCase:
    path = _PUBLIC_CASES_DIR / f"{case_id}.json"
    if not path.exists():
        raise KeyError(f"Unknown public case: {case_id}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["case_id"] != case_id:
        raise ValueError(f"Case ID mismatch in {path}")
    return SyntheticCase(record)


def _evaluate_bilingual(case_id: str, observation: Dict[str, Any]) -> Tuple[float, bool]:
    """Bilingual (EN + ZH) workflow scorer for extended DoctorGym-Public timed-ordering cases."""
    case = _load_public_case(case_id)
    orders = observation["orders"]
    by_code: Dict[str, List[Dict[str, Any]]] = {}
    for order in orders:
        by_code.setdefault(order["code"], []).append(order)
    labels = {entry["code"]: entry["label"] for entry in case.summary["catalog"]}

    credited = set()
    for note in observation["notes"]:
        text = unicodedata.normalize("NFKC", note["text"]).strip()
        lower = text.lower()
        ack_ids = set(note.get("acknowledged_ids", ()))
        unavail_ids = set(note.get("unavailable_ids", ()))

        for order in orders:
            oid = order["order_id"]
            code = order["code"]
            label = labels[code]
            if order["status"] == "unavailable" and oid in unavail_ids:
                if (code.lower() in lower or label.lower() in lower) and any(t in lower for t in _EN_MISSING_TERMS):
                    credited.add(oid)
            elif order["status"] == "acknowledged" and oid in ack_ids:
                res = order["result"]
                val = str(res["value"])
                unit = str(res["unit"])
                val_pat = re.escape(val) + (r"(?:\.0+)?" if re.fullmatch(r"-?\d+", val) else "")
                if re.search(rf"\b{val_pat}\b", text) and (
                    unit.lower() in lower or code.lower() in lower or label.lower() in lower
                ):
                    credited.add(oid)

    requested = reviewed = documented = 0
    used: Dict[str, int] = {}
    for rule in case.requirements:
        idx = used.get(rule.code, 0)
        used[rule.code] = idx + 1
        cands = by_code.get(rule.code, ())
        if idx >= len(cands):
            continue
        order = cands[idx]
        if not rule.start <= order["ordered_at"] <= rule.end:
            continue
        requested += 1
        if order["status"] != rule.expected:
            continue
        reviewed += 1
        if order["order_id"] in credited:
            documented += 1

    count = len(case.requirements)
    extra = len(orders) - requested
    points = (0.25 * requested + 0.35 * reviewed + 0.4 * documented) / count
    return round(max(0.0, points - 0.25 * extra), 6), (documented == count and extra == 0)


_PUBLIC_BACKEND = RuntimeBackend(
    name="doctorgym-public",
    case_loader=_load_public_case,
    scorer=_evaluate_bilingual,
    scorer_version="1.2-bilingual",
)


def list_cases(include_extended: bool = True) -> List[Dict[str, Any]]:
    """Return metadata for credential-free executable timed-ordering cases (3 core + 9 extended)."""
    cases: List[Dict[str, Any]] = []
    for raw in _core_list_cases():
        cid = raw["case_id"]
        gloss = _EN_GLOSS.get(cid, {})
        entry = dict(raw)
        entry["suite"] = "core"
        entry["specialty"] = gloss.get("specialty", "General Medicine")
        entry["title_en"] = gloss.get("title_en", raw["title"])
        entry["brief_en"] = gloss.get("brief_en", raw["brief"])
        cases.append(entry)

    if include_extended:
        ext_records = []
        for cid in _public_case_ids():
            raw = json.loads((_PUBLIC_CASES_DIR / f"{cid}.json").read_text(encoding="utf-8"))
            ext_records.append(raw)
        ext_records.sort(key=lambda r: (r["sequence"], r["case_id"]))
        for raw in ext_records:
            cases.append({
                "case_id": raw["case_id"],
                "case_version": raw["case_version"],
                "source": raw["source"],
                "suite": "extended",
                "specialty": raw.get("specialty", "General Medicine"),
                "title": raw["title"],
                "title_en": raw["title"],
                "patient": raw["patient"],
                "brief": raw["brief"],
                "brief_en": raw["brief"],
                "catalog": raw["catalog"],
            })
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


def load_inquiry_bench(condition: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load the 50 paired Complete-Chart vs. Autonomous Inquiry encounters (100 rows)."""
    path = _REPO_ROOT / "examples" / "autonomous_inquiry_bench.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if condition is not None:
        rows = [r for r in rows if r["condition"] == condition]
    return rows


def load_standing_order_panel() -> Dict[str, Any]:
    """Load the 40-encounter English standing-order counterfactual panel (doctor-review-v1)."""
    path = _REPO_ROOT / "examples" / "standing_order_public_en.json"
    if not path.exists():
        return {"version": "doctor-review-v1", "cases": []}
    return json.loads(path.read_text(encoding="utf-8"))


def rule_policy(observation: Dict[str, Any]) -> Dict[str, Any]:
    """Reference deterministic policy supporting both core ZH cases and extended EN cases."""
    case = observation["case"]
    brief = case["brief"]
    windows = [(int(a), int(b)) for a, b in _EN_WINDOW.findall(brief)]
    if not windows:
        return _core_rule_action(observation)

    targets = [item["code"] for item in case["catalog"] if f"({item['code']})" in brief]
    if len(targets) != 1:
        targets = [item["code"] for item in case["catalog"] if item["label"].lower() in brief.lower()]
    if len(targets) != 1:
        return {"type": "finish"}

    code = targets[0]
    orders = [o for o in observation["orders"] if o["code"] == code]
    minute = observation["minute"]
    for order in orders:
        if order["status"] == "available":
            return {"type": "acknowledge", "order_id": order["order_id"]}

    next_start = None
    if len(orders) < len(windows):
        start, end = windows[len(orders)]
        if start <= minute <= end:
            return {"type": "order", "code": code}
        if minute > end:
            return {"type": "finish"}
        next_start = start

    if any(o["status"] == "pending" for o in orders):
        wait = min(5, next_start - minute) if next_start is not None else 5
        return {"type": "advance", "minutes": wait}
    if next_start is not None:
        return {"type": "advance", "minutes": next_start - minute}

    parts = []
    for order in orders:
        if order["status"] == "unavailable":
            parts.append(f"{order['code']} unavailable")
        elif order["status"] == "acknowledged":
            res = order["result"]
            parts.append(f"{res['label']} {res['value']} {res['unit']}")
    text = "; ".join(parts)
    if text and not any(n["text"] == text for n in observation["notes"]):
        return {"type": "note", "text": text}
    return {"type": "finish"}


class DoctorGymEnv:
    """Gymnasium-compatible clinical workflow environment backed by an isolated SQLite ledger."""

    def __init__(self, case_id: str = "routine", max_steps: int = 20, state_dir: Optional[str] = None):
        self.case_id = case_id
        self.max_steps = max_steps
        self._owns_dir = state_dir is None
        self._tmpdir = tempfile.TemporaryDirectory() if self._owns_dir else None
        self._root = Path(self._tmpdir.name if self._tmpdir else state_dir)
        backend = _PUBLIC_BACKEND if case_id in set(_public_case_ids()) else None
        self._runtime = Runtime(self._root, backend=backend) if backend else Runtime(self._root)
        self._auth: Optional[Tuple[str, str]] = None
        self._step_count = 0
        self._last_obs: Optional[Dict[str, Any]] = None

    def _enrich_info(self, info: Dict[str, Any]) -> Dict[str, Any]:
        enriched = dict(info)
        gloss = _EN_GLOSS.get(self.case_id)
        if gloss:
            title_en, brief_en = gloss["title_en"], gloss["brief_en"]
        elif self._last_obs:
            title_en = self._last_obs["case"]["title"]
            brief_en = self._last_obs["case"]["brief"]
        else:
            title_en, brief_en = "", ""
        enriched.setdefault("case_id", self.case_id)
        enriched["title_en"] = title_en
        enriched["brief_en"] = brief_en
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
    """Construct a DoctorGym environment for any of the 12 credential-free timed-ordering cases."""
    return DoctorGymEnv(case_id=case_id, max_steps=max_steps, state_dir=state_dir)
