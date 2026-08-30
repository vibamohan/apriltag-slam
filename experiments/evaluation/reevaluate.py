#!/usr/bin/env python3
"""Recompute results entirely from saved bags/features, truth, and estimates."""

import argparse
import json
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "runners"))
from harness import aggregate, evaluate_one


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result_directory", type=Path)
    args = parser.parse_args()
    target = args.result_directory.resolve()
    if (target / "scenario.yaml").exists():
        evaluate_one(target)
        print(target / "summary.txt")
        return
    manifest = yaml.safe_load((target / "suite_manifest.yaml").read_text())
    by_name = {item["name"].lower().replace("-", "_"): item for item in manifest["scenarios"]}
    records = []
    for run_dir in sorted((target / "runs").iterdir()):
        if not run_dir.is_dir():
            continue
        if (run_dir / "FAILED.json").exists() and not (run_dir / "features").exists():
            reason = json.loads((run_dir / "FAILED.json").read_text()).get("reason")
            records.append({"id": run_dir.name, "status": "failed",
                            "scenario": by_name[run_dir.name], "reason": reason})
            continue
        try:
            records.append({"id": run_dir.name, "status": "completed",
                            "scenario": by_name[run_dir.name], "metrics": evaluate_one(run_dir)})
        except Exception as error:
            records.append({"id": run_dir.name, "status": "failed",
                            "scenario": by_name[run_dir.name], "reason": str(error)})
    aggregate(target, records)


if __name__ == "__main__":
    main()
