#!/usr/bin/env python3
"""Fail closed unless a focused qualification report clears remediation margins."""

import argparse
import hashlib
import json
from pathlib import Path


MARGINS = {
    "false_moved_alarms_per_simulated_hour": ("maximum", 0.5),
    "moved_recall": ("minimum", 0.85),
    "moved_repair_success_rate": ("minimum", 0.90),
    "positive_recovery_rate": ("minimum", 1.0),
    "false_repair_rate": ("maximum", 0.0),
    "absolute_accuracy_nonworsening_rate": ("minimum", 1.0),
}


def check(name, value, comparison, threshold):
    if value is None:
        return {"value": None, "threshold": threshold, "comparison": comparison, "passed": False}
    passed = value <= threshold if comparison == "maximum" else value >= threshold
    return {"value": value, "threshold": threshold, "comparison": comparison, "passed": passed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    detection = report.get("audits", {}).get("detection", {}).get("metrics", {})
    repair = report.get("audits", {}).get("repair", {}).get("metrics", {})
    values = {**detection, **{name: repair.get(name) for name in (
        "moved_repair_success_rate", "positive_recovery_rate", "false_repair_rate",
        "absolute_accuracy_nonworsening_rate")}}
    checks = {name: check(name, values.get(name), comparison, threshold)
              for name, (comparison, threshold) in MARGINS.items()}
    evidence_complete = report.get("evidence_complete") is True
    result = {"schema_version": 1, "source_report": str(args.report.resolve()),
              "source_report_sha256": hashlib.sha256(args.report.read_bytes()).hexdigest(),
              "evidence_complete": evidence_complete,
              "checks": checks,
              "passed": evidence_complete and all(item["passed"] for item in checks.values())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(args.output)
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
