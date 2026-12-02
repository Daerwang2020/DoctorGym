"""Run cheap synthetic workflow baselines, optionally retaining the local episode databases."""

import argparse
import hashlib
import json
import platform
import random
import re
import sqlite3
import statistics
import tempfile
import time
from contextlib import nullcontext

from . import __version__
from .evidence import list_cases
from .runtime import Runtime


BENCHMARK_VERSION = "1.0"
# The scenario tells the human and the policies when each request should be made.
_WINDOW = re.compile(r"第\s*(\d+)\s*[–—-]\s*(\d+)\s*分钟")


def _note(orders):
    entries = []
    for order in orders:
        if order["status"] == "unavailable":
            entries.append(f"{order['code']} 无可用结果")
        elif order["status"] == "acknowledged":
            result = order["result"]
            entries.append(f"{result['label']} {result['value']} {result['unit']}")
    return "。".join(entries)


def rule_action(observation):
    """Choose one next action using only the same public fields seen by the clinician.

    Handles the published single-test, one-or-more-window synthetic instruction format.
    It has no reference values, case IDs, hidden release times, or evaluator access.
    """
    case = observation["case"]
    targets = [item["code"] for item in case["catalog"] if item["label"] in case["brief"]]
    windows = [(int(a), int(b)) for a, b in _WINDOW.findall(case["brief"])]
    if len(targets) != 1 or not windows:
        return {"type": "finish"}

    code = targets[0]
    orders = [order for order in observation["orders"] if order["code"] == code]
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

    if any(order["status"] == "pending" for order in orders):
        # The release timestamp is hidden. Poll, stopping at any earlier public order window.
        wait = min(5, next_start - minute) if next_start is not None else 5
        return {"type": "advance", "minutes": wait}
    if next_start is not None:
        return {"type": "advance", "minutes": next_start - minute}

    text = _note(orders)
    if text and not any(note["text"] == text for note in observation["notes"]):
        return {"type": "note", "text": text}
    return {"type": "finish"}


def _random_action(observation, rng):
    """Uniformly sample a currently available action family and then its parameters."""
    available = [order for order in observation["orders"] if order["status"] == "available"]
    choices = ["advance", "finish", "order", "note"]
    if available:
        choices.append("acknowledge")
    kind = rng.choice(choices)
    if kind == "order":
        return {"type": kind, "code": rng.choice(observation["case"]["catalog"])["code"]}
    if kind == "advance":
        return {"type": kind, "minutes": rng.choice((1, 5, 15))}
    if kind == "acknowledge":
        return {"type": kind, "order_id": rng.choice(available)["order_id"]}
    if kind == "note":
        return {"type": kind, "text": _note(observation["orders"]) or "已查看模拟病历。"}
    return {"type": kind}


def _update_digest(digest, record):
    encoded = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest.update(encoded.encode("utf-8"))
    digest.update(b"\n")


def _trial(runtime, policy, case_id, seed, max_steps):
    started = time.perf_counter()
    episode = runtime.create(case_id, seed)
    observation = episode["observation"]
    auth = (episode["episode_id"], episode["token"])
    rng = random.Random(f"{case_id}/{seed}")
    digest = hashlib.sha256()
    _update_digest(digest, observation)
    cumulative_reward = 0.0
    outcome = "budget_exhausted"
    for step in range(1, max_steps + 1):
        action = rule_action(observation) if policy == "rule" else _random_action(observation, rng)
        response = runtime.step(*auth, action, str(step))
        observation = response["observation"]
        _update_digest(digest, [action, response])
        cumulative_reward += response["reward"]
        if response["terminated"]:
            outcome = "success" if response["info"].get("success") else "finished_unsuccessfully"
            break
        if response["truncated"]:
            outcome = "truncated"
            break
    return {
        "policy": policy, "case_id": case_id, "case_version": observation["case"]["case_version"],
        "seed": seed, "outcome": outcome, "success": outcome == "success", "steps": step,
        "cumulative_reward": round(cumulative_reward, 6), "simulated_minutes": observation["minute"],
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        "trajectory_sha256": digest.hexdigest(),
    }


def run_benchmark(runtime, case_ids=None, policies=("rule", "random"), repeats=1, seed=0, max_steps=20):
    """Run paired policy trials at the same case/seed and semantic action budget."""
    known = [case["case_id"] for case in list_cases()]
    case_ids = list(known if case_ids is None else case_ids)
    policies = list(policies)
    if not case_ids or len(case_ids) != len(set(case_ids)) or any(case not in known for case in case_ids):
        raise ValueError("Choose distinct published cases: " + ", ".join(known))
    if not policies or len(policies) != len(set(policies)) or any(p not in {"rule", "random"} for p in policies):
        raise ValueError("Choose rule and/or random once each")
    if type(repeats) is not int or repeats < 1 or type(max_steps) is not int or max_steps < 1:
        raise ValueError("repeats and max_steps must be positive integers")
    if type(seed) is not int or seed < -(2**63) or seed + repeats - 1 >= 2**63:
        raise ValueError("Trial seeds must fit a signed 64-bit integer")
    trials = [_trial(runtime, policy, case_id, seed + run, max_steps)
              for case_id in case_ids for run in range(repeats) for policy in policies]
    summary = {}
    for policy in policies:
        rows = [row for row in trials if row["policy"] == policy]
        successes = sum(row["success"] for row in rows)
        summary[policy] = {
            "runs": len(rows), "successes": successes, "failures": len(rows) - successes,
            "budget_exhausted": sum(row["outcome"] == "budget_exhausted" for row in rows),
            "success_rate": successes / len(rows), "mean_steps": statistics.mean(row["steps"] for row in rows),
            "mean_elapsed_ms": round(statistics.mean(row["elapsed_ms"] for row in rows), 3),
        }
    return {
        "benchmark_version": BENCHMARK_VERSION, "runtime_version": __version__,
        "backend": runtime.backend.name, "evaluator_version": runtime.backend.scorer_version,
        "python_version": platform.python_version(),
        "sqlite_version": sqlite3.sqlite_version, "domain": "synthetic_workflow", "transport": "local_runtime",
        "interpretation": "合成工作流工程验证。用时包含本机策略与 SQLite，不衡量临床有效性。",
        "config": {"case_ids": case_ids, "policies": policies, "seed_start": seed,
                   "repeats": repeats, "max_steps": max_steps},
        "summary": summary, "trials": trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", dest="cases", help="Case to include (repeatable; default all)")
    parser.add_argument("--policy", choices=("both", "rule", "random"), default="both")
    parser.add_argument("--repeats", type=int, default=1, help="Paired seeds per case")
    parser.add_argument("--seed", type=int, default=0, help="First seed in the paired sequence")
    parser.add_argument("--max-steps", type=int, default=20, help="Maximum actions, including finish")
    parser.add_argument("--state-dir", help="Keep local episode databases here; default uses a temporary directory")
    args = parser.parse_args()
    policies = ("rule", "random") if args.policy == "both" else (args.policy,)
    directory = nullcontext(args.state_dir) if args.state_dir else tempfile.TemporaryDirectory()
    with directory as path:
        try:
            report = run_benchmark(Runtime(path), args.cases, policies, args.repeats, args.seed, args.max_steps)
        except ValueError as exc:
            parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
