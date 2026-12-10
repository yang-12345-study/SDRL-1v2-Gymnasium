"""Source checks and whole-bank initialization validation, without model weights."""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
import gymnasium
import numpy as np
from .testing import load_cases, make_test_env

ROOT = Path(__file__).resolve().parent

def verify_sources():
    manifest = json.loads((ROOT / "data/source_manifest.json").read_text(encoding="utf-8"))
    for row in manifest["frozen_files"]:
        path = ROOT / row["path"]
        if path.stat().st_size != row["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise RuntimeError("Original source/case file changed: " + row["path"])
    return {"status": "PASS", "original_files": len(manifest["frozen_files"])}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-hard-initials", action="store_true", help="Verify all 1,000 original initial hashes; fail on any difference")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {"source_verification": verify_sources(),
              "runtime": {"python": sys.version, "platform": platform.platform(),
                          "numpy": np.__version__, "gymnasium": gymnasium.__version__}}
    if args.all_hard_initials:
        checked, mismatches = 0, []
        for domain in ("aero",):
            for case in load_cases(domain, "hard"):
                env = make_test_env(domain, case_id=case["case_id"], strict_initial=False)
                try:
                    _, info = env.reset()
                    checked += 1
                    if not info["initial_sha256_matches"]:
                        mismatches.append({"domain": domain, "case_id": case["case_id"],
                                           "actual": info["initial_sha256"], "expected": info["expected_initial_sha256"]})
                finally:
                    env.close()
        report["all_hard_initials"] = {"checked": checked, "mismatches": mismatches,
                                       "status": "PASS" if not mismatches else "FAIL_NUMERICAL_RUNTIME_DIFFERS"}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report.get("all_hard_initials", {}).get("mismatches"):
        raise SystemExit(1)

if __name__ == "__main__":
    main()
