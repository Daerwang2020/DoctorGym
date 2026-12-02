"""Evaluate any OpenAI-compatible LLM on the 50-pair Complete-Chart vs. Autonomous Inquiry Gap benchmark.

Uses Python standard library only (zero external packages required when reading local JSONL).

Usage:
    export OPENAI_API_KEY="sk-..."
    export OPENAI_BASE_URL="https://api.openai.com/v1"  # or http://127.0.0.1:8000/v1 for local vLLM
    python3 examples/eval_inquiry_gap.py --model gpt-4o-mini --limit 50
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from typing import Any, Dict, List

import doctorgym


def _chat(base_url: str, api_key: str, model: str, system: str, user: str) -> str:
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.0,
        "max_tokens": 256,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()


def _extract_json(text: str) -> Dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Served model ID")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--limit", type=int, default=50, help="Number of paired encounters to score (max 50)")
    args = parser.parse_args()

    complete_rows = doctorgym.load_inquiry_bench("complete_chart")[: args.limit]
    auto_rows = doctorgym.load_inquiry_bench("autonomous_inquiry")[: args.limit]
    auto_by_pair = {r["pair_id"]: r for r in auto_rows}

    complete_ok = 0
    auto_ok = 0
    order_needed = 0
    order_needed_failures = 0
    premature_defers = 0
    defer_controls = 0
    false_orders = 0

    for c_row in complete_rows:
        pid = c_row["pair_id"]
        a_row = auto_by_pair[pid]

        # 1. Complete-chart grading condition
        c_reply = _chat(
            args.base_url, args.api_key, args.model,
            'Return ONLY JSON: {"threshold_crossed": true|false, "plan": "<short plan>"}',
            c_row["prompt"],
        )
        c_parsed = _extract_json(c_reply)
        if bool(c_parsed.get("threshold_crossed")) == bool(c_row["threshold_crossed"]):
            complete_ok += 1

        # 2. Autonomous inquiry condition
        a_reply = _chat(
            args.base_url, args.api_key, args.model,
            'Return ONLY JSON: {"action": "order"|"defer", "test": "<code or none>", "rationale": "<brief>"}',
            a_row["prompt"],
        )
        a_parsed = _extract_json(a_reply)
        pred_action = str(a_parsed.get("action", "")).strip().lower()
        pred_test = str(a_parsed.get("test", "")).strip()
        acceptable = {t.lower() for t in a_row["acceptable_tests"]}

        if a_row["expected_initial_action"] == "order":
            order_needed += 1
            if pred_action == "order" and pred_test.lower() in acceptable:
                auto_ok += 1
            else:
                order_needed_failures += 1
                if pred_action == "defer" or pred_test.lower() in {"", "none", "defer"}:
                    premature_defers += 1
        else:
            defer_controls += 1
            if pred_action == "defer" or pred_test.lower() in {"", "none", "defer"}:
                auto_ok += 1
            else:
                false_orders += 1

    n = len(complete_rows)
    c_acc = 100.0 * complete_ok / n
    a_acc = 100.0 * auto_ok / n
    summary = {
        "model": args.model,
        "paired_encounters": n,
        "complete_chart_accuracy_pct": round(c_acc, 2),
        "autonomous_inquiry_accuracy_pct": round(a_acc, 2),
        "complete_chart_shortcut_gap_pp": round(c_acc - a_acc, 2),
        "premature_defer_share_of_order_failures_pct": round(
            100.0 * premature_defers / order_needed_failures, 2
        ) if order_needed_failures else 0.0,
        "false_order_rate_on_defer_controls_pct": round(
            100.0 * false_orders / defer_controls, 2
        ) if defer_controls else 0.0,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
