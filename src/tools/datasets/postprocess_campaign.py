#!/usr/bin/env python3
"""Extract, evaluate, log, and curate every completed campaign run exactly once."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
EVALUATION = ROOT / "src/tools/evaluation"
sys.path.insert(0, str(EVALUATION))
from publication_study import append_gazebo_log  # noqa: E402
from curate_runs import curate  # noqa: E402


def command(*values):
    subprocess.run([sys.executable, *map(str, values)], cwd=ROOT, check=True)


def jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def postprocess(runs, output, required_revision, minimum_minority_windows=5):
    records = []
    for trial_path in sorted(runs.glob("*/trial.json")):
        directory = trial_path.parent
        metadata = json.loads(trial_path.read_text())
        if metadata.get("status") != "validated":
            continue
        marker = directory / "campaign_postprocess.json"
        if marker.exists():
            records.append(json.loads(marker.read_text()))
            continue
        evaluation = directory / "evaluation.json"
        try:
            if not (directory / "features" / "decision_windows.jsonl").exists():
                command(ROOT / "scripts" / "localization_tools.py", "datasets",
                        "extract-features", directory)
            command(EVALUATION / "evaluate.py",
                    directory / "features/decision_windows.jsonl", "--output", evaluation,
                    "--bootstrap-iterations", 0)
        except subprocess.CalledProcessError as error:
            # No result summary exists, so the mandatory Gazebo log must not be
            # populated with invented N/A metrics. Preserve the evaluator
            # failure and continue curating the remaining independent runs.
            record = {"schema_version": 1, "trial_id": metadata["trial"]["id"],
                      "evaluation": None, "gazebo_log_appended": False,
                      "result": "EVALUATOR_FAILURE", "returncode": error.returncode,
                      "limitations": ["feature extraction or evaluation failed"]}
            marker.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
            records.append(record)
            continue
        metric = json.loads(evaluation.read_text())
        trial = metadata["trial"]
        expected = trial.get("expected", {}).get("diagnosis")
        health = metric.get("per_class", {}).get(expected, {})
        event = metric.get("per_class_event_detection", {}).get(expected, {})
        detection = event.get("detection_rate")
        limitations = []
        if metric.get("event_coverage_rate") != 1.0:
            limitations.append(f"event coverage was {metric.get('event_coverage_rate')}")
        if health.get("recall") is None or health.get("recall") < .40:
            limitations.append(f"{expected} recall was {health.get('recall')}")
        if detection is not None and detection < 1.0:
            limitations.append(f"{expected} event detection rate was {detection}")
        status = "PARTIAL" if limitations else "PASS"
        repair_rows = []
        for row in jsonl(directory / "features" / "repairs.jsonl"):
            converted = dict(row)
            if "repair_committed" not in converted:
                outcome = converted.get("outcome")
                converted["repair_committed"] = (True if outcome == "committed" else
                                                  False if outcome in ("rejected", "rolled_back")
                                                  else None)
            repair_rows.append(converted)
        append_gazebo_log(trial, directory.resolve(), status,
                          reason="; ".join(limitations) if limitations else None,
                          metrics={"health": health, "detection_rate": detection,
                                   "latency": metric.get("detection_latency_seconds_median"),
                                   "translation_rmse": metric.get("translation_rmse"),
                                   "ate_rmse": metric.get("ate_rmse"),
                                   "repair_success": metric.get("moved_repair_success_rate"),
                                   "duration": metadata.get("duration"),
                                   "repair_rows": repair_rows})
        record = {"schema_version": 1, "trial_id": trial["id"],
                  "evaluation": str(evaluation.resolve()), "gazebo_log_appended": True,
                  "result": status, "limitations": limitations}
        marker.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        records.append(record)
    payload = curate(runs, required_revision, minimum_minority_windows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return {"processed": len(records), "accepted": payload["accepted_count"],
            "rejected": payload["rejected_count"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--required-git-revision", required=True)
    parser.add_argument("--minimum-minority-windows", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(postprocess(args.runs, args.output, args.required_git_revision,
                                 args.minimum_minority_windows), indent=2))


if __name__ == "__main__":
    main()
