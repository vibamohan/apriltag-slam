#!/usr/bin/env python3
"""Create a fresh-seed focused manifest for Q10 remediation validation."""

import argparse
import hashlib
import json
from pathlib import Path


FOCUSED_CONDITIONS = {


git add .
git commit -m "pass q10"
git push 


git push

gt 

    "high_noise", "robot_fault_mild", "robot_fault_severe", "rotated_10deg",
    "rotated_30deg", "rotated_60deg", "static", "translated_10cm",
    "translated_20cm",
}


def generate(source, target, repetitions, seed_offset, repair, completed_output=None,
             conditions=None):
    value = json.loads(source.read_text())
    bases = {}
    for trial in value["trials"]:
        if trial.get("condition") not in FOCUSED_CONDITIONS:
            continue
        if conditions and trial.get("condition") not in conditions:
            continue
        if trial.get("ablation") != "proposed":
            continue
        if trial.get("observation_robust_model", "least_squares") != "least_squares":
            continue
        if repair and (trial.get("repair_strategy") != "new_landmark_epoch" or
                       trial.get("repair_region_policy") != "observation_induced"):
            continue
        bases.setdefault((trial["world"], trial["condition"]), trial)
    trials = []
    for base_index, (_, base) in enumerate(sorted(bases.items())):
        for repetition in range(repetitions):
            trial = dict(base)
            trial["split"] = "test"
            # A repair-readiness campaign must exercise the commit and safety
            # paths.  Qualification source manifests can contain detection
            # rows with mutation disabled; never inherit that mode here.
            trial["mutation_enabled"] = bool(repair)
            if repair:
                trial.setdefault("expected", {})["repair"] = (
                    trial.get("event", {}).get("label") in {"translated", "rotated"})
            trial["seed"] = int(base["seed"]) + seed_offset + repetition
            trial["id"] = (f"focused_remediation_{'repair' if repair else 'detection'}_"
                           f"{base_index:02d}_{base['world'].removesuffix('_world')}_"
                           f"{base['condition']}_{repetition:02d}")
            trials.append(trial)
    if completed_output:
        completed = set()
        for metadata_path in completed_output.glob("*/trial.json"):
            metadata = json.loads(metadata_path.read_text())
            if metadata.get("status") == "validated":
                completed.add(metadata.get("trial", {}).get("id"))
        trials = [trial for trial in trials if trial["id"] not in completed]
    if not trials:
        raise ValueError("focused remediation manifest is empty")
    value["name"] = target.stem
    value["trials"] = trials
    value["qualification_protocol"] = {
        "source_manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "development_only": True,
        "repetitions_per_world_condition": repetitions,
        "seed_offset": seed_offset,
        "deployed_method_only": True,
        "evaluation_split": "test",
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    return len(trials)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--repetitions", type=int, required=True)
    parser.add_argument("--seed-offset", type=int, required=True)
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--condition", action="append", dest="conditions",
                        help="include only this focused condition; repeat as needed")
    parser.add_argument("--completed-output", type=Path,
                        help="omit trials already carrying status=validated in this directory")
    args = parser.parse_args()
    print(generate(args.source, args.target, args.repetitions, args.seed_offset, args.repair,
                   args.completed_output, set(args.conditions or [])))


if __name__ == "__main__":
    main()
