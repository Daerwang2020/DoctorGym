"""Run the fictional benchmark from a clean checkout and emit an aggregate receipt."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
PANEL = "examples/clinical_review_demo.json"
RELEASE = "v0.1.0"


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, check=True,
                          text=True, stdout=subprocess.PIPE).stdout


def verify(interfaces, native):
    result = dict(release=RELEASE, cohort="fictional", clinical_rating_used=False)
    with TemporaryDirectory() as path:
        root = Path(path)
        ordering = json.loads(run("-m", "clinicalworld.benchmark", "--policy", "both", "--seed", "47"))
        result["ordering_suite"] = {k: {m: v[m] for m in ("runs", "successes", "budget_exhausted")}
                                    for k, v in ordering["summary"].items()}
        if result["ordering_suite"]["rule"]["runs"] != 3 or result["ordering_suite"]["rule"]["successes"] != 3:
            raise ValueError("The ordering suite should pass 3/3 with its reference policy")
        branches = json.loads(run("scripts/run_clinical_review_pair.py", "--panel", PANEL,
                                  "--out", str(root / "pair"), "--synthetic-smoke"))
        if branches != {"allocated": 2, "executed": 2, "failed": 0}:
            raise ValueError("The fictional evidence pair should execute both independent branches")
        result["evidence_pair"] = branches
        if interfaces:
            if __package__:
                from .compare_clinical_evidence_arms import compare
            else:
                from compare_clinical_evidence_arms import compare

            result["interfaces"] = {}
            for name, channel, opts in (
                ("mcp_reassessment", "mcp", ()), ("semantic_gui_reassessment", "semantic", ()),
                ("mcp_chronological", "mcp", ("--chronological",)),
            ):
                out = root / name
                run("scripts/run_clinical_review_channels.py", "--panel", PANEL, "--out", str(out),
                    "--channel", channel, "--synthetic-smoke", *opts)
                run("scripts/audit_clinical_review_channels.py", "--panel", PANEL, "--out", str(out),
                    "--model", "synthetic-script", "--snapshot", "fixture-v1", "--single-channel", channel,
                    "--aggregate", str(out / "summary.json"), "--cases", str(out / "audit.json"))
                audit = json.loads((out / "summary.json").read_bytes())["channels"][channel]
                counts = audit["counts"]
                if (audit["allocated"], counts["workflow_complete"], counts["ledger_changed"]) != (1, 1, 1):
                    raise ValueError("Scripted interface loop should close with one verified write")
                if opts and counts["chronological_closed"] != 1:
                    raise ValueError("Chronological fixture must order, wait and read the result")
                result["interfaces"][name] = dict(allocated=1, verified_closures=1, verified_writes=1,
                                                   model_free_turns=audit["model_turns"])
            result["interactive_disclosure_pair"] = {}
            for channel, disclosed in (("mcp", "mcp_reassessment"), ("semantic", "semantic_gui_reassessment")):
                masked = root / "masked"
                run("scripts/run_clinical_review_channels.py", "--panel", PANEL, "--out", str(masked),
                    "--channel", channel, "--synthetic-smoke", "--masked-report")
                check = compare(ROOT / PANEL, masked, root / disclosed, (channel,))
                cell = check["channels"][channel]
                hidden = cell["arm_results"]["masked"]["counts"]
                if (hidden["report_delivered"] or hidden["ledger_changed"] or not hidden["workflow_complete"]
                        or cell["paired"]["ledger_changed"]["disclosed_only"] != 1):
                    raise ValueError("The fictional interactive evidence intervention failed")
                result["interactive_disclosure_pair"][channel] = dict(independent_sessions=2,
                    withheld_report_visible=False, masked_closures=1, disclosed_writes=1)
        if native:
            result["native_openemr"] = {}
            for action, expected in (("add", 14), ("replace", 18), ("stop", 18)):
                receipt = run("scripts/verify_clinical_review_native.py", "--smoke", PANEL, "--operation", action)
                if f"PASS synthetic native {action} in {expected} one-action steps" not in receipt:
                    raise ValueError("Unexpected native pointer receipt")
                result["native_openemr"][action] = dict(verified=True, pointer_and_keyboard_actions=expected)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interfaces", action="store_true")
    parser.add_argument("--native", action="store_true", help="Run after seeding the isolated fictional OpenEMR")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = json.dumps(verify(args.interfaces, args.native), ensure_ascii=False, indent=2) + "\n"
    if args.out:
        with args.out.open("x", encoding="utf-8") as output:
            output.write(payload)
    print(payload, end="")
