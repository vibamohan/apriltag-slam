#!/usr/bin/env python3
"""Produce a deterministic, machine-readable qualification remediation audit."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


CURRENT_CAUSAL_THRESHOLDS = {
    "residual": 3.0,
    "incoherent_candidate_residual": 22.0,
    "maximum_candidate_dispersion": 0.03,
    "minimum_candidate_dispersion": 0.002,
    "minimum_translation": 0.035,
    "minimum_rotation": 0.150,
    "maximum_target_neighbor_inconsistency": 0.725,
    "minimum_robot_fault_neighbor_inconsistency": 0.75,
    "minimum_viewpoints": 3,
    "minimum_robot_fault_neighbors": 2,
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def false_alarm_episodes(rows, minimum_seconds=1.0):
    grouped = defaultdict(list)
    for row in rows:
        if row.get("truth") != "moved":
            grouped[(row.get("trial_id", row.get("run_id")), row.get("landmark_id"))].append(row)
    episodes = []
    for (trial_id, landmark_id), group in sorted(grouped.items()):
        start = last = None
        truth = world = condition = None
        for row in sorted(group, key=lambda item: float(item.get("timestamp", 0.0))):
            timestamp = float(row.get("timestamp", 0.0))
            if row.get("prediction") == "moved":
                start = timestamp if start is None else start
                last = timestamp
                truth, world, condition = row.get("truth"), row.get("world"), row.get("condition")
            elif start is not None:
                if last - start >= minimum_seconds:
                    episodes.append({"trial_id": trial_id, "landmark_id": landmark_id,
                                     "truth": truth, "world": world, "condition": condition,
                                     "start": start, "end": last, "duration": last - start})
                start = last = None
        if start is not None and last - start >= minimum_seconds:
            episodes.append({"trial_id": trial_id, "landmark_id": landmark_id,
                             "truth": truth, "world": world, "condition": condition,
                             "start": start, "end": last, "duration": last - start})
    return episodes


def causal_gate_audit(row, thresholds=CURRENT_CAUSAL_THRESHOLDS):
    innovation = float(row.get("innovation_mahalanobis") or 0.0)
    translation = float(row.get("candidate_reference_translation") or 0.0)
    rotation = float(row.get("candidate_reference_rotation") or 0.0)
    dispersion = float(row.get("candidate_pose_dispersion") or 0.0)
    viewpoints = int(row.get("independent_viewpoint_count") or 0)
    inconsistent_neighbors = int(row.get("inconsistent_neighbor_landmark_count") or 0)
    neighbor_fraction = float(row.get("neighbor_inconsistency_fraction") or 0.0)
    material = (translation >= thresholds["minimum_translation"] or
                rotation >= thresholds["minimum_rotation"] or
                (innovation > thresholds["incoherent_candidate_residual"] and
                 (translation >= 0.5 * thresholds["minimum_translation"] or
                  rotation >= 0.5 * thresholds["minimum_rotation"])))
    coherent = (dispersion <= thresholds["maximum_candidate_dispersion"] or
                innovation > thresholds["incoherent_candidate_residual"])
    checks = {
        "residual": innovation > thresholds["residual"],
        "viewpoints": viewpoints >= thresholds["minimum_viewpoints"],
        "minimum_dispersion": dispersion >= thresholds["minimum_candidate_dispersion"],
        "material_change": material,
        "candidate_coherence": coherent,
        "target_neighbor_fraction": (
            neighbor_fraction < thresholds["maximum_target_neighbor_inconsistency"]),
    }
    return {
        "target_local_gate": all(checks.values()),
        "direct_shared_fault_gate": (
            checks["residual"] and
            inconsistent_neighbors >= thresholds["minimum_robot_fault_neighbors"] and
            neighbor_fraction >=
            thresholds["minimum_robot_fault_neighbor_inconsistency"]),
        "checks": checks,
    }


def detection_audit(rows):
    # Study aggregates contain the proposed method and several comparator
    # ablations in one JSONL file. Diagnose the proposed qualification result
    # exclusively when it is present; otherwise retain compact fixture and
    # legacy-file compatibility.
    if any(row.get("ablation") == "proposed" for row in rows):
        rows = [row for row in rows if row.get("ablation") == "proposed"]
    episodes = false_alarm_episodes(rows)
    misses = [row for row in rows if row.get("truth") == "moved" and
              int(row.get("independent_viewpoint_count") or 0) >= 3 and
              row.get("prediction") != "moved"]
    miss_strata = Counter(
        (row.get("world"), row.get("condition"), row.get("prediction")) for row in misses)
    robot_fault_misses = [row for row in misses if row.get("prediction") == "robot_fault"]
    gate_results = [causal_gate_audit(row) for row in robot_fault_misses]
    return {
        "sustained_false_alarm_episode_count": len(episodes),
        "sustained_false_alarm_episodes": episodes,
        "false_alarm_episodes_by_world": dict(Counter(row["world"] for row in episodes)),
        "false_alarm_episodes_by_condition": dict(Counter(row["condition"] for row in episodes)),
        "supported_moved_miss_count": len(misses),
        "supported_moved_misses_by_prediction": dict(Counter(row.get("prediction") for row in misses)),
        "supported_moved_misses_by_trial": dict(Counter(row.get("trial_id") for row in misses)),
        "supported_moved_miss_strata": [
            {"world": world, "condition": condition, "prediction": prediction,
             "count": count}
            for (world, condition, prediction), count in sorted(miss_strata.items())],
        "causal_gate_thresholds": CURRENT_CAUSAL_THRESHOLDS,
        "robot_fault_miss_causal_audit": {
            "count": len(robot_fault_misses),
            "target_local_gate_count": sum(
                result["target_local_gate"] for result in gate_results),
            "direct_shared_fault_gate_count": sum(
                result["direct_shared_fault_gate"] for result in gate_results),
            "target_local_rejection_counts": {
                name: sum(not result["checks"][name] for result in gate_results)
                for name in next(iter(gate_results), {"checks": {}})["checks"]
            },
        },
    }


def repair_audit(rows):
    if any(row.get("ablation") == "proposed" for row in rows):
        rows = [row for row in rows if row.get("ablation") == "proposed"]
    trials = defaultdict(list)
    for row in rows:
        if row.get("truth") == "moved":
            trials[row.get("trial_id", row.get("run_id"))].append(row)
    summaries = []
    for trial_id, group in sorted(trials.items()):
        proposals = [row for row in group if row.get("record_type") != "repair_trial_outcome"]
        commits = [row for row in proposals if row.get("repair_committed") is True]
        summaries.append({
            "trial_id": trial_id,
            "world": group[0].get("world"),
            "condition": group[0].get("condition"),
            "proposal_count": len(proposals),
            "commit_count": len(commits),
            "rejection_reasons": dict(Counter(
                row.get("rollback_reason") or "missing_reason" for row in proposals
                if row.get("repair_committed") is False)),
        })
    nonpositive = [
        {key: row.get(key) for key in (
            "trial_id", "world", "condition", "position_error_before", "position_error_after",
            "recovery_improvement", "held_out_pixel_rmse_before", "held_out_pixel_rmse_after")}
        for row in rows if row.get("repair_committed") is True and
        row.get("recovery_improvement") is not None and row["recovery_improvement"] <= 0]
    return {"moved_trials": summaries, "nonpositive_recovery_commits": nonpositive}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("detection", type=Path)
    parser.add_argument("repair", type=Path)
    parser.add_argument("--qualification-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "schema_version": 1,
        "detection": detection_audit(read_jsonl(args.detection)),
        "repair": repair_audit(read_jsonl(args.repair)),
    }
    if args.qualification_report:
        report = json.loads(args.qualification_report.read_text())
        result["failed_gates"] = report.get("failed_gates", {})
        result["ready_to_begin_manuscript"] = report.get("ready_to_begin_manuscript", False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
