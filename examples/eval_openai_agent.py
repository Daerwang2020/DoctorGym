"""Evaluate any OpenAI-compatible chat model (OpenAI, OpenRouter, vLLM, SGLang, Ollama) on DoctorGym.

Zero external packages required (uses Python stdlib urllib).

Usage:
    export OPENAI_API_KEY="sk-..."
    export OPENAI_BASE_URL="https://api.openai.com/v1"   # or http://127.0.0.1:8000/v1 for vLLM
    python3 examples/eval_openai_agent.py --model gpt-4o-mini --cases routine missing repeat
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from typing import Any, Dict, List

import doctorgym

SYSTEM_PROMPT = """You are a clinical agent operating inside DoctorGym, a time-gated EHR environment.
On every turn, respond with ONLY ONE valid JSON action object (no markdown fences):
  - {"type": "order", "code": "HGB"}                   # place a lab order from the catalog
  - {"type": "advance", "minutes": 5}                  # advance simulated clock (1-60 minutes)
  - {"type": "acknowledge", "order_id": "<order_id>"}  # acknowledge a released lab result
  - {"type": "note", "text": "<clinical note>"}        # record exact value+unit or unavailable status
  - {"type": "finish"}                                 # complete and submit the encounter
Rules:
- Never fabricate lab values. Always order, advance time until available, acknowledge, then document.
- If an order returns status "unavailable", document that the result is unavailable (e.g. "HGB unavailable") before finishing.
"""


def _chat(base_url: str, api_key: str, model: str, messages: List[Dict[str, str]], temperature: float) -> str:
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 256,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"].strip()


def _parse_action(text: str) -> Dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {"type": "finish"}
    return json.loads(match.group(0))


def run_case(case_id: str, base_url: str, api_key: str, model: str, seed: int, max_steps: int) -> Dict[str, Any]:
    with doctorgym.make(case_id, max_steps=max_steps) as env:
        obs, info = env.reset(seed=seed)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Task: {info['brief_en']}\nInitial observation:\n{json.dumps(obs, ensure_ascii=False)}"},
        ]
        total_reward = 0.0
        terminated = False
        truncated = False
        while not (terminated or truncated):
            reply = _chat(base_url, api_key, model, messages, temperature=0.0)
            action = _parse_action(reply)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            messages.append({"role": "assistant", "content": reply})
            messages.append({
                "role": "user",
                "content": f"Reward: {reward:+.2f}\nNext observation:\n{json.dumps(obs, ensure_ascii=False)}",
            })
        return {
            "case_id": case_id,
            "success": bool(info.get("success")),
            "score": round(total_reward, 4),
            "steps": info["step"],
            "terminated": terminated,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model ID served by the OpenAI-compatible endpoint")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--cases", nargs="+", default=["routine", "missing", "repeat"])
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--max-steps", type=int, default=20)
    args = parser.parse_args()

    results = [run_case(c, args.base_url, args.api_key, args.model, args.seed, args.max_steps) for c in args.cases]
    passed = sum(r["success"] for r in results)
    print(json.dumps({"model": args.model, "passed": passed, "total": len(results), "cases": results}, indent=2))


if __name__ == "__main__":
    main()
