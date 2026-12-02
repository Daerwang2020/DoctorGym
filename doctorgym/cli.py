"""Command-line interface for DoctorGym (verify, demo, tracks, leaderboard, eval)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from .env import (
    list_cases,
    list_tracks,
    load_inquiry_bench,
    load_leaderboard,
    load_standing_order_panel,
    make,
    rule_policy,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_script(script_name: str, extra_args: List[str]) -> int:
    script = _REPO_ROOT / "scripts" / script_name
    if not script.exists():
        print(f"Error: script not found at {script}", file=sys.stderr)
        return 1
    proc = subprocess.run([sys.executable, str(script), *extra_args], cwd=_REPO_ROOT)
    return proc.returncode


def _cmd_verify(args: argparse.Namespace) -> int:
    extra = []
    if args.interfaces:
        extra.append("--interfaces")
    if args.native:
        extra.append("--native")
    return _run_script("verify_public_preview.py", extra)


def _cmd_demo(args: argparse.Namespace) -> int:
    cases = [c["case_id"] for c in list_cases()] if args.case == "all" else [args.case]
    for cid in cases:
        with make(cid, max_steps=args.max_steps) as env:
            obs, info = env.reset(seed=args.seed)
            print(f"\n=== DoctorGym Case: {cid} — {info['title_en']} ===")
            print(f"Instruction: {info['brief_en']}")
            total_reward = 0.0
            terminated = False
            truncated = False
            while not (terminated or truncated):
                action = rule_policy(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                print(
                    f"  step {info['step']:2d} | t={obs['minute']:2d}m | "
                    f"action={json.dumps(action, ensure_ascii=False)} | r={reward:+.2f}"
                )
            status = "SUCCESS" if info.get("success") else "FAILED"
            print(f"--> Result: {status} | score={total_reward:.2f} | steps={info['step']}")
    return 0


def _cmd_tracks(_args: argparse.Namespace) -> int:
    cases = list_cases()
    inquiry = load_inquiry_bench()
    panel = load_standing_order_panel()
    print(f"DoctorGym-Public credential-free suite ({len(inquiry) + 2*len(panel['cases']) + len(cases)} items):")
    print(f"  - autonomous_inquiry_bench     : {len(inquiry)} rows ({len(inquiry)//2} paired encounters x 2 conditions)")
    print(f"  - standing_order_counterfactual: {2*len(panel['cases'])} rows ({len(panel['cases'])} encounters x Disclosed/Masked)")
    print(f"  - timed_ordering_bench         : {len(cases)} executable SQLite episodes:")
    for c in cases:
        print(f"      * {c['case_id']:<22} [{c['specialty']:<18}] {c['title_en']}")
    print("\nFrozen clinical benchmark track catalog (benchmark/tasks.json):")
    for t in list_tracks():
        print(f"  - {t['id']:<34} | source={t['source']:<24} | mode={t['mode']}")
    return 0


def _cmd_leaderboard(_args: argparse.Namespace) -> int:
    rows = load_leaderboard()
    if not rows:
        print("results/model_results.csv not found.", file=sys.stderr)
        return 1
    cols = list(rows[0].keys())
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    header = " | ".join(f"{c:<{widths[c]}}" for c in cols)
    print(header)
    print("-+-".join("-" * widths[c] for c in cols))
    for r in rows:
        print(" | ".join(f"{str(r[c]):<{widths[c]}}" for c in cols))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    panel = args.panel
    base_cmd = [
        "--panel", panel,
        "--channel", args.channel,
        "--endpoint", args.endpoint,
        "--model", args.model,
        "--snapshot", args.snapshot,
        "--steps", str(args.steps),
        "--seed", str(args.seed),
        "--max-tokens", str(args.max_tokens),
    ]
    if args.form_v2:
        base_cmd.append("--form-v2")
    if args.native_coordinates:
        base_cmd.extend(["--native-coordinates", args.native_coordinates])

    disclosed_dir = out_dir / "disclosed" if args.paired else out_dir
    rc = _run_script("run_clinical_review_channels.py", [*base_cmd, "--out", str(disclosed_dir)])
    if rc != 0:
        return rc
    rc = _run_script(
        "audit_clinical_review_channels.py",
        [
            "--panel", panel,
            "--out", str(disclosed_dir),
            "--model", args.model,
            "--snapshot", args.snapshot,
            "--single-channel", args.channel,
            "--aggregate", str(disclosed_dir / "summary.json"),
            "--cases", str(disclosed_dir / "cases.json"),
        ],
    )
    if rc != 0 or not args.paired:
        return rc

    masked_dir = out_dir / "masked"
    rc = _run_script(
        "run_clinical_review_channels.py",
        [*base_cmd, "--masked-report", "--out", str(masked_dir)],
    )
    if rc != 0:
        return rc
    return _run_script(
        "compare_clinical_evidence_arms.py",
        [
            "--panel", panel,
            "--masked", str(masked_dir),
            "--disclosed", str(disclosed_dir),
            "--channels", args.channel,
            "--out", str(out_dir / "paired_comparison.json"),
        ],
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="doctorgym",
        description="DoctorGym CLI — verify environments, inspect leaderboards, and evaluate clinical agents.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify", help="Run credential-free verification checks")
    p_verify.add_argument("--interfaces", action="store_true", help="Include MCP + Semantic DOM + chronological checks")
    p_verify.add_argument("--native", action="store_true", help="Include native OpenEMR 8.5.0 checks")
    p_verify.set_defaults(func=_cmd_verify)

    p_demo = sub.add_parser("demo", help="Run interactive step-by-step walkthrough on executable timed-ordering cases")
    p_demo.add_argument("--case", default="routine", help="Case ID (e.g. routine, kcl_recheck, lactate_clearance, or all)")
    p_demo.add_argument("--seed", type=int, default=47)
    p_demo.add_argument("--max-steps", type=int, default=20)
    p_demo.set_defaults(func=_cmd_demo)

    p_tracks = sub.add_parser("tracks", help="List DoctorGym-Public open benchmark items and all 10 frozen tracks")
    p_tracks.set_defaults(func=_cmd_tracks)

    p_lb = sub.add_parser("leaderboard", help="Print the frozen 10-track benchmark leaderboard")
    p_lb.set_defaults(func=_cmd_leaderboard)

    p_eval = sub.add_parser("eval", help="Evaluate an OpenAI-compatible model and run the 4-stage SQLite auditor")
    p_eval.add_argument("--endpoint", required=True, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8000)")
    p_eval.add_argument("--model", required=True, help="Served model ID")
    p_eval.add_argument("--snapshot", default="unspecified", help="Immutable model snapshot or revision ID")
    p_eval.add_argument("--channel", default="mcp", choices=("mcp", "semantic", "native"))
    p_eval.add_argument("--panel", default="examples/standing_order_public_en.json")
    p_eval.add_argument("--out", default="runs/eval")
    p_eval.add_argument("--steps", type=int, default=20)
    p_eval.add_argument("--seed", type=int, default=47)
    p_eval.add_argument("--max-tokens", type=int, default=512)
    p_eval.add_argument("--paired", action="store_true", help="Run both Disclosed and Masked arms and compare")
    p_eval.add_argument("--form-v2", action="store_true", help="Enable inactive-field schema tolerance")
    p_eval.add_argument("--native-coordinates", choices=("pixels", "normalized_1000"), default=None)
    p_eval.set_defaults(func=_cmd_eval)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
