#!/usr/bin/env python3
"""Bind focused remediation metrics to complete, validated Gazebo manifests."""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validated_evidence(manifest_path, results):
    manifest = json.loads(manifest_path.read_text())
    expected = {trial["id"]: trial for trial in manifest["trials"]}
    validated = []
    missing = []
    invalid = []
    for trial_id, expected_trial in expected.items():
        metadata_path = results / trial_id / "trial.json"
        if not metadata_path.is_file():
            missing.append(trial_id)
            continue
        metadata = json.loads(metadata_path.read_text())
        actual = metadata.get("trial", {})
        if (metadata.get("status") != "validated" or
                actual.get("id") != trial_id or
                actual.get("seed") != expected_trial.get("seed")):
            invalid.append({"trial_id": trial_id, "status": metadata.get("status"),
                            "expected_seed": expected_trial.get("seed"),
                            "actual_seed": actual.get("seed")})
            continue
        validated.append(trial_id)
    return {
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256(manifest_path),
        "results": str(results.resolve()),
        "expected_trial_count": len(expected),
        "validated_trial_count": len(validated),
        "missing_trials": sorted(missing),
        "invalid_trials": invalid,
        "complete": len(validated) == len(expected) and not missing and not invalid,
    }


def metric_audit(artifacts, filename):
    path = artifacts / filename
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"input_path": str(path.resolve()), "input_sha256": sha256(path),
            "metrics": json.loads(path.read_text())}


def generate(detection_manifest, detection_results, detection_artifacts,
             repair_manifest, repair_results, repair_artifacts):
    detection_evidence = validated_evidence(detection_manifest, detection_results)
    repair_evidence = validated_evidence(repair_manifest, repair_results)
    report = {
        "schema_version": 1,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "evidence": {
            "detection": detection_evidence,
            "repair": repair_evidence,
        },
        "audits": {
            "detection": metric_audit(detection_artifacts,
                                      "test_diagnosis_metrics.json"),
            "repair": metric_audit(repair_artifacts, "test_repair_metrics.json"),
        },
    }
    report["evidence_complete"] = detection_evidence["complete"] and repair_evidence["complete"]
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detection-manifest", type=Path, required=True)
    parser.add_argument("--detection-results", type=Path, required=True)
    parser.add_argument("--detection-artifacts", type=Path, required=True)
    parser.add_argument("--repair-manifest", type=Path, required=True)
    parser.add_argument("--repair-results", type=Path, required=True)
    parser.add_argument("--repair-artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = generate(args.detection_manifest, args.detection_results,
                      args.detection_artifacts, args.repair_manifest,
                      args.repair_results, args.repair_artifacts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(args.output)
    raise SystemExit(0 if report["evidence_complete"] else 1)


if __name__ == "__main__":
    main()
