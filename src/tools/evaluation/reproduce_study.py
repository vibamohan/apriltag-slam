#!/usr/bin/env python3
"""Rebuild the claim audit from immutable bags without modifying the archive."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]
EVALUATION = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def materialize(manifest_path, source, target):
    manifest = json.loads(manifest_path.read_text())
    target.mkdir(parents=True)
    for trial in manifest["trials"]:
        original = source / trial["id"]
        staged = target / trial["id"]
        staged.mkdir()
        shutil.copy2(original / "trial.json", staged / "trial.json")
        (staged / "bag").symlink_to((original / "bag").resolve(), target_is_directory=True)


def command(*values):
    subprocess.run([sys.executable, *map(str, values)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    study = args.study_root.resolve()
    output = args.output.resolve()
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                            cwd=ROOT, check=True, text=True,
                            capture_output=True).stdout.strip()
    if status:
        raise RuntimeError(
            "claim-audit reproduction requires a clean tracked checkout; "
            f"modified paths: {status.splitlines()}")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite reproduction output: {output}")
    command(EVALUATION / "study_archive.py", study, "--verify")
    state = json.loads((study / "study_state.json").read_text())
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                              text=True, capture_output=True).stdout.strip()
    if revision != state.get("git_revision"):
        raise RuntimeError(
            f"checkout revision {revision} does not match study {state.get('git_revision')}")
    output.mkdir(parents=True)
    diagnosis_results = output / "diagnosis_results"
    repair_results = output / "repair_results"
    materialize(study / "manifests" / "diagnosis.json", study / "diagnosis",
                diagnosis_results)
    materialize(study / "manifests" / "repair.json", study / "repair", repair_results)
    command(EVALUATION / "run_study.py", study / "manifests" / "diagnosis.json",
            diagnosis_results, output / "diagnosis_artifacts", "--skip-recording")
    model = output / "diagnosis_artifacts" / "calibrated_models.yaml"
    command(EVALUATION / "run_study.py", study / "manifests" / "repair.json",
            repair_results, output / "repair_artifacts", "--skip-recording",
            "--model-config", model)
    original = study / "repair_artifacts" / "claim_audit.json"
    reproduced = output / "repair_artifacts" / "claim_audit.json"
    if json.loads(original.read_text()) != json.loads(reproduced.read_text()):
        raise RuntimeError("reproduced claim audit differs from the frozen audit")
    record = {"schema_version": 1, "git_revision": revision,
              "original_claim_audit_sha256": sha256(original),
              "reproduced_claim_audit_sha256": sha256(reproduced)}
    (output / "reproduction.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(output / "reproduction.json")


if __name__ == "__main__":
    main()
