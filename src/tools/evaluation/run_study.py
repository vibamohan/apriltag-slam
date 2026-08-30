#!/usr/bin/env python3
"""Run, normalize, calibrate, and evaluate one frozen study manifest."""

import argparse
from bisect import bisect_left
import copy
import json
import math
import numpy as np
from pathlib import Path
import subprocess
import sys
import yaml


ROOT = Path(__file__).resolve().parents[3]
EVALUATION = ROOT / "src" / "tools" / "evaluation"
REQUIRED_DIAGNOSIS_METHODS = {
    "proposed", "residual_threshold", "temporal_only", "perception_only",
    "graph_only", "huber", "dcs", "switchable_constraints"}
REQUIRED_REPAIR_STRATEGIES = {
    "discard_remap", "overwrite", "global_epoch_optimization", "new_landmark_epoch"}
REQUIRED_LOCAL_SELECTION_POLICIES = {
    "connected_poses", "temporal_window", "observation_induced"}


def command(*values):
    subprocess.run([sys.executable, *map(str, values)], check=True)


def rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path, values):
    with path.open("w") as stream:
        for value in values:
            stream.write(json.dumps(value, sort_keys=True) + "\n")


def annotate_trajectory_diagnosis(trajectories, decisions, tolerance_seconds=.26):
    """Project calibrated landmark decisions onto robot-trajectory samples.

    A landmark event uses its explicitly recorded affected landmark. Global
    robot-pose faults and healthy controls use the strongest contemporaneous
    non-healthy alarm, matching the runtime safety interpretation that any
    landmark may raise a system-level diagnostic alarm.
    """
    by_trial = {}
    for decision in decisions:
        trial_id = decision.get("trial_id")
        timestamp = float(decision.get("timestamp", 0.0))
        by_trial.setdefault(trial_id, {}).setdefault(timestamp, []).append(decision)
    trial_times = {trial_id: sorted(buckets) for trial_id, buckets in by_trial.items()}

    for trajectory in trajectories:
        trial_id = trajectory.get("trial_id")
        times = trial_times.get(trial_id, [])
        if not times or trajectory.get("timestamp") is None:
            trajectory["prediction"] = None
            trajectory["probabilities"] = None
            continue
        timestamp = float(trajectory["timestamp"])
        index = bisect_left(times, timestamp)
        nearby_times = times[max(0, index - 1):min(len(times), index + 1)]
        nearest_time = min(nearby_times, key=lambda value: abs(value - timestamp))
        if abs(nearest_time - timestamp) > tolerance_seconds:
            trajectory["prediction"] = None
            trajectory["probabilities"] = None
            continue
        contemporaneous = by_trial[trial_id][nearest_time]
        affected = trajectory.get("affected_landmark_id")
        if affected is not None:
            targeted = [row for row in contemporaneous
                        if row.get("landmark_id") == affected]
            if targeted:
                contemporaneous = targeted
        alarms = [row for row in contemporaneous
                  if row.get("prediction") not in (None, "healthy")]
        selectable = alarms or [row for row in contemporaneous
                                if row.get("prediction") is not None]
        if not selectable:
            trajectory["prediction"] = None
            trajectory["probabilities"] = None
            continue
        selected = max(
            selectable,
            key=lambda row: float((row.get("probabilities") or {}).get(
                row.get("prediction"), 0.0)))
        trajectory["prediction"] = selected.get("prediction")
        trajectory["probabilities"] = selected.get("probabilities")
    return trajectories


def percentile(values, probability):
    values = sorted(float(value) for value in values if value is not None)
    if not values:
        return None
    position = (len(values) - 1) * probability
    lower, upper = int(math.floor(position)), int(math.ceil(position))
    if lower == upper:
        return values[lower]
    return values[lower] * (upper - position) + values[upper] * (position - lower)


def rmse(values):
    values = [float(value) for value in values if value is not None]
    return math.sqrt(sum(value * value for value in values) / len(values)) if values else None


def annotate_repair_outcomes(repairs, decisions, trajectory):
    """Join committed transactions to independently aligned truth metrics."""
    for repair in repairs:
        if not repair.get("repair_committed") or repair.get("timestamp") is None:
            continue
        timestamp = float(repair["timestamp"])
        affected = set(repair.get("affected_state_ids") or [])
        landmark_rows = sorted(
            (row for row in decisions
             if row.get("translation_error") is not None and
             (not affected or row.get("landmark_id") in affected)),
            key=lambda row: float(row.get("timestamp", 0.)))
        before = [row for row in landmark_rows if float(row.get("timestamp", 0.)) < timestamp]
        after = [row for row in landmark_rows if float(row.get("timestamp", 0.)) >= timestamp]
        repair["position_error_before"] = (
            float(before[-1]["translation_error"]) if before else None)
        repair["position_error_after"] = (
            float(after[0]["translation_error"]) if after else None)
        repair["rotation_error_before"] = (
            float(before[-1]["rotation_error"])
            if before and before[-1].get("rotation_error") is not None else None)
        repair["rotation_error_after"] = (
            float(after[0]["rotation_error"])
            if after and after[0].get("rotation_error") is not None else None)
        rotation_primary = str(repair.get("condition", "")).startswith("rotated")
        repair["primary_accuracy_error"] = "rotation" if rotation_primary else "position"
        repair["primary_error_before"] = (
            repair["rotation_error_before"] if rotation_primary
            else repair["position_error_before"])
        repair["primary_error_after"] = (
            repair["rotation_error_after"] if rotation_primary
            else repair["position_error_after"])
        failure = [row.get("trajectory_absolute_error") for row in trajectory
                   if row.get("phase") == "failure" and
                   row.get("trajectory_absolute_error") is not None]
        post = [row.get("trajectory_absolute_error") for row in trajectory
                if row.get("phase") == "post_repair" and
                row.get("trajectory_absolute_error") is not None]
        matched_count = min(len(failure), len(post))
        matched_failure = failure[-matched_count:] if matched_count else []
        matched_post = post[:matched_count] if matched_count else []
        before_rmse, after_rmse = rmse(matched_failure), rmse(matched_post)
        repair["recovery_sample_count"] = matched_count
        repair["recovery_before"] = before_rmse
        repair["recovery_after"] = after_rmse
        repair["recovery_improvement"] = (
            (before_rmse - after_rmse) / before_rmse
            if before_rmse not in (None, 0) and after_rmse is not None else None)
    return repairs


def add_phase_metrics(path, trajectory_rows):
    value = json.loads(path.read_text())
    phase_rmse = {phase: rmse([row.get("trajectory_absolute_error") for row in trajectory_rows
                               if row.get("phase") == phase])
                  for phase in ("baseline", "pre_failure", "failure", "post_repair")}
    before, after = phase_rmse["failure"], phase_rmse["post_repair"]
    value["phase_ate_rmse"] = phase_rmse
    value["recovery_improvement"] = ((before - after) / before
                                     if before not in (None, 0) and after is not None else None)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def gaussian_score(value, positives, negatives):
    def likelihood(samples):
        if not samples:
            return 1e-12
        center = sum(samples) / len(samples)
        variance = max(1e-4, sum((sample - center) ** 2 for sample in samples) / len(samples))
        return math.exp(-.5 * (value - center) ** 2 / variance) / math.sqrt(variance)
    positive = likelihood(positives)
    negative = likelihood(negatives)
    return positive / (positive + negative)


def add_diagnosis_baselines(grouped):
    training = [row for row in grouped["train"]["decision_windows"]
                if row.get("ablation", "proposed") == "proposed"]
    moved_quality = [float(row.get("quality_score", 0.)) for row in training
                     if row.get("truth") == "moved"]
    other_quality = [float(row.get("quality_score", 0.)) for row in training
                     if row.get("truth") != "moved"]
    for split in grouped:
        proposed = [row for row in grouped[split]["decision_windows"]
                    if row.get("ablation", "proposed") == "proposed"]
        derived = []
        ewma = {}
        consecutive_perception_anomalies = {}
        for row in sorted(proposed, key=lambda item: (item.get("trial_id", ""),
                                                       item.get("landmark_id", -1),
                                                       item.get("timestamp", 0.))):
            residual = max(0., float(row.get("innovation_mahalanobis") or 0.))
            neighbor = min(1., max(0., float(row.get("neighbor_inconsistency_fraction") or 0.)))
            quality = float(row.get("quality_score", 0.))
            scores = {
                "residual_threshold": 1. - math.exp(-residual / 16.8),
                "graph_only": (1. - math.exp(-residual / 16.8)) * (1. - neighbor),
                "perception_only": gaussian_score(quality, moved_quality, other_quality),
            }
            key = (row.get("trial_id"), row.get("landmark_id"))
            if scores["perception_only"] >= .5:
                consecutive_perception_anomalies[key] = (
                    consecutive_perception_anomalies.get(key, 0) + 1)
            else:
                consecutive_perception_anomalies[key] = 0
            scores["temporal_only"] = float(consecutive_perception_anomalies[key] >= 3)
            ewma[key] = .7 * ewma.get(key, residual) + .3 * residual
            scores["residual_ewma"] = 1. - math.exp(-ewma[key] / 16.8)
            for method, score in scores.items():
                baseline = copy.deepcopy(row)
                baseline["ablation"] = method
                baseline["prediction"] = "moved" if score >= .5 else "healthy"
                baseline["probabilities"] = {"moved": score, "healthy": 1. - score}
                derived.append(baseline)
        grouped[split]["decision_windows"].extend(derived)


def apply_calibrated_health(rows_to_score, configuration):
    states = ["healthy", "moved", "robot_fault", "missing", "occluded_or_degraded"]
    parameters = configuration["landmark_health_estimator"]["ros__parameters"]
    transition = parameters["transition_matrix"]
    means = parameters["emission_feature_means"]
    deviations = parameters["emission_feature_stddevs"]
    memoryless_emissions = bool(parameters.get("memoryless_emissions", False))
    state_prior = parameters.get("state_prior", [.94, .02, .01, .01, .02])
    if len(state_prior) != len(states) or sum(state_prior) <= 0:
        raise ValueError("state_prior must contain five nonnegative values")
    decision_bias = parameters.get("decision_log_bias", [0.] * len(states))
    if len(decision_bias) != len(states):
        raise ValueError("decision_log_bias must contain one value per health state")
    beliefs = {}
    consecutive_misses = {}
    recent_high_residuals = {}
    recent_candidate_motion = {}
    consecutive_causal_displacement = {}
    confirmed_moved = set()
    output = []
    for row in sorted(rows_to_score, key=lambda item: (item.get("trial_id", ""),
                                                        item.get("timestamp", 0.),
                                                        item.get("landmark_id", -1))):
        key = (row.get("trial_id"), row.get("landmark_id"),
               row.get("ablation", "proposed"), row.get("map_version", 0))
        prior = beliefs.get(key, state_prior)
        if memoryless_emissions:
            predicted = [value / sum(state_prior) for value in state_prior]
        else:
            predicted = []
            for destination in range(5):
                predicted.append(sum(prior[source] * transition[source * 5 + destination] /
                                     sum(transition[source * 5:(source + 1) * 5])
                                     for source in range(5)))
        detected = row.get("was_detected", row.get("innovation_mahalanobis") is not None)
        supported = 0.
        inconsistent = 0
        quality = 0.
        if detected:
            consecutive_misses[key] = 0
            innovation = max(0., float(row.get("innovation_mahalanobis") or 0.))
            viewpoints = int(row.get("independent_viewpoint_count") or 0)
            inconsistent = int(row.get("inconsistent_neighbor_landmark_count") or 0)
            neighbor_inconsistency = min(
                1., max(0., float(row.get("neighbor_inconsistency_fraction") or 0.)))
            supported = (innovation if
                         innovation > float(parameters.get("residual_threshold", 3.0)) and
                         viewpoints >= int(parameters.get("minimum_moved_viewpoints", 3)) and
                         float(row.get("candidate_pose_dispersion") or 0.) >=
                         float(parameters.get("minimum_moved_candidate_dispersion", .002)) and
                         (float(row.get("candidate_pose_dispersion") or 0.) <=
                          float(parameters.get(
                              "maximum_single_neighbor_candidate_dispersion", .030)) or
                          innovation > float(parameters.get(
                              "incoherent_candidate_residual_threshold", 22.0))) and
                         ((float(row.get("candidate_reference_translation") or 0.) >=
                          float(parameters.get("minimum_moved_translation", .035)) or
                          float(row.get("candidate_reference_rotation") or 0.) >=
                          float(parameters.get("minimum_moved_rotation", .150)) or
                          (innovation > float(parameters.get(
                               "incoherent_candidate_residual_threshold", 22.0)) and
                           (float(row.get("candidate_reference_translation") or 0.) >=
                                .5 * float(parameters.get("minimum_moved_translation", .035)) or
                            float(row.get("candidate_reference_rotation") or 0.) >=
                                .5 * float(parameters.get(
                                    "minimum_moved_rotation", .150)))))) and
                         neighbor_inconsistency < float(parameters.get(
                             "maximum_target_local_neighbor_inconsistency", .725)) else 0.)
            consensus_key = (row.get("trial_id", row.get("run_id")),
                             row.get("map_version", 0))
            timestamp = float(row.get("timestamp", 0.))
            motion = recent_candidate_motion.setdefault(consensus_key, {})
            peer_memory = float(parameters.get("candidate_peer_memory_seconds", 3.0))
            motion = {landmark: recent for landmark, recent in motion.items()
                      if timestamp - recent[0] <= peer_memory}
            recent_candidate_motion[consensus_key] = motion
            minimum_translation = float(parameters.get("minimum_moved_translation", .035))
            minimum_rotation = float(parameters.get("minimum_moved_rotation", .150))
            candidate_score = max(
                float(row.get("candidate_reference_translation") or 0.) / minimum_translation,
                float(row.get("candidate_reference_rotation") or 0.) / minimum_rotation)
            strongest_peer_score = max(
                (recent[1] for landmark, recent in motion.items()
                 if landmark != row.get("landmark_id")), default=0.)
            if viewpoints >= int(parameters.get("minimum_moved_viewpoints", 3)):
                motion[row.get("landmark_id")] = (timestamp, candidate_score)
            # Comparable candidate motion at another landmark is graph-wide
            # drift, not independent confirmation that this target moved.
            # Apply this guard only to the irreversible latch; the ordinary
            # HMM and distributed-fault classifier continue to consume the
            # unmodified instantaneous evidence.
            peer_motion_conflict = (
                strongest_peer_score >= 1. and
                candidate_score < float(parameters.get(
                    "candidate_dominance_ratio", 1.15)) * strongest_peer_score)
            latch_supported = supported > 0. and not peer_motion_conflict
            if peer_motion_conflict:
                supported = 0.
            causal_count = (consecutive_causal_displacement.get(key, 0) + 1
                            if latch_supported else 0)
            consecutive_causal_displacement[key] = causal_count
            if causal_count >= int(parameters.get("moved_latch_confirmation_count", 4)):
                confirmed_moved.add(key)
            # A physically displaced map landmark remains displaced until a
            # repair creates a new map version. Do not let later graph
            # adaptation erase an already multi-view-confirmed causal event.
            if key in confirmed_moved:
                supported = max(innovation, float(parameters.get("residual_threshold", 3.0)) + 1.)
            quality = min(1., float(row.get("quality_score", 0.)))
            features = [math.log1p(supported), quality,
                        (neighbor_inconsistency if inconsistent >= 1 else 0.),
                        max(0., float(row.get("candidate_pose_dispersion") or 0.)), 1.]
            log_likelihood = []
            for state in range(5):
                value = 0.
                for feature in range(5):
                    sigma = max(.05, deviations[state * 5 + feature])
                    z = (features[feature] - means[state * 5 + feature]) / sigma
                    value += -.5 * z * z - math.log(sigma)
                log_likelihood.append(max(-100., value))
        else:
            consecutive_misses[key] = consecutive_misses.get(key, 0) + 1
            persistent_missing = consecutive_misses[key] >= int(
                parameters.get("missing_persistence_count", 12))
            p_detect = min(1., max(0., float(row.get("detection_probability", 1.))))
            likelihood = [max(1e-6, .1 * (1. - p_detect)), .05, .02,
                          max(.5, p_detect) if persistent_missing else .02,
                          .02 if persistent_missing else max(.5, p_detect)]
            log_likelihood = [math.log(value) for value in likelihood]
        log_weights = [math.log(max(predicted[index], 1e-12)) + log_likelihood[index]
                       for index in range(5)]
        maximum = max(log_weights)
        posterior = [math.exp(value - maximum) for value in log_weights]
        normalizer = sum(posterior)
        posterior = [value / normalizer for value in posterior]
        if not detected:
            missing = states.index("missing")
            temporary = states.index("occluded_or_degraded")
            if persistent_missing:
                posterior[missing] += posterior[temporary]
                posterior[temporary] = 0.
            else:
                posterior[temporary] += posterior[missing]
                posterior[missing] = 0.
        consensus_key = (row.get("trial_id", row.get("run_id")), row.get("map_version", 0))
        consensus = recent_high_residuals.setdefault(consensus_key, {})
        timestamp = float(row.get("timestamp", 0.))
        consensus_window = float(parameters.get("robot_fault_consensus_window_seconds", .2))
        consensus = {landmark: seen for landmark, seen in consensus.items()
                     if timestamp - seen <= consensus_window}
        recent_high_residuals[consensus_key] = consensus
        if detected and innovation > float(parameters.get("single_neighbor_residual_threshold", 5.)):
            consensus[row.get("landmark_id")] = timestamp
        cross_landmark_fault = (detected and
                                innovation > float(parameters.get(
                                    "single_neighbor_residual_threshold", 5.)) and
                                len(consensus) >= int(parameters.get(
                                    "minimum_robot_fault_neighbors", 2)))
        previous_state = max(range(5), key=lambda index: prior[index])
        post_fault_incoherent_candidate = (
            previous_state == states.index("robot_fault") and supported > 0. and
            float(row.get("candidate_pose_dispersion") or 0.) > float(parameters.get(
                "maximum_single_neighbor_candidate_dispersion", .030)))
        if cross_landmark_fault or post_fault_incoherent_candidate:
            posterior = [.0225, .0225, .91, .0225, .0225]
        elif detected and supported > 0.:
            posterior = [.0225, .91, .0225, .0225, .0225]
        elif (detected and innovation > float(parameters.get("residual_threshold", 3.0))
              and inconsistent >= int(parameters.get("minimum_robot_fault_neighbors", 2))
              and neighbor_inconsistency >= float(parameters.get(
                  "minimum_robot_fault_neighbor_inconsistency", .75))):
            posterior = [.0225, .0225, .91, .0225, .0225]
        elif (detected and max(range(5), key=lambda index: prior[index]) in (0, 2) and
              innovation <= float(parameters.get("residual_threshold", 12.0)) and
              quality >= .5):
            posterior = [.91, .0225, .0225, .0225, .0225]
        # Keep the recursive Bayesian belief untouched by validation-selected
        # decision calibration.  The bias changes only the reported decision,
        # avoiding feedback that would make calibration sequence-dependent.
        beliefs[key] = posterior
        calibrated = [posterior[index] * math.exp(float(decision_bias[index]))
                      for index in range(5)]
        calibrated_total = sum(calibrated)
        calibrated = [value / calibrated_total for value in calibrated]
        scored = copy.deepcopy(row)
        scored["probabilities"] = dict(zip(states, calibrated))
        scored["prediction"] = states[max(range(5), key=calibrated.__getitem__)]
        output.append(scored)
    return output


def collect(manifest, results, artifacts):
    grouped = {split: {kind: [] for kind in (
        "observations", "decision_windows", "repairs", "trajectory")}
               for split in ("train", "validation", "test")}
    for trial in manifest["trials"]:
        trial_dir = results / trial["id"]
        feature_dir = trial_dir / "features"
        if not feature_dir.exists():
            command(ROOT / "scripts" / "localization_tools.py", "datasets", "extract-features", trial_dir)
        command("-m", "localization_tools", "datasets", "replay-trial", trial_dir)
        split = trial.get("split", "train")
        trajectory = rows(feature_dir / "trajectory.jsonl")
        decisions = rows(feature_dir / "decision_windows.jsonl")
        repairs = annotate_repair_outcomes(
            rows(feature_dir / "repairs.jsonl"), decisions, trajectory)
        static_drift_reference = (percentile(
            [row.get("trajectory_absolute_error") for row in trajectory], .95)
            if trial.get("expected", {}).get("diagnosis") == "healthy" else None)
        for kind in grouped[split]:
            values = ({"trajectory": trajectory, "decision_windows": decisions,
                       "repairs": repairs}.get(kind) or
                      rows(feature_dir / f"{kind}.jsonl"))
            if kind == "repairs" and static_drift_reference is not None:
                for value in values:
                    value["static_control_drift_reference"] = static_drift_reference
            grouped[split][kind].extend(values)
            if kind == "repairs" and not values:
                metadata = json.loads((trial_dir / "trial.json").read_text())
                grouped[split][kind].append({
                    "record_type": "repair_trial_outcome",
                    "run_id": metadata["run_id"], "trial_id": trial["id"],
                    "truth": trial.get("expected", {}).get("diagnosis"),
                    "world": trial.get("world"), "condition": trial.get("condition"),
                    "seed": trial.get("seed"), "split": trial.get("split", "unassigned"),
                    "ablation": trial.get("ablation", "proposed"),
                    "repair_strategy": trial.get(
                        "repair_strategy", "new_landmark_epoch"),
                    "region_policy": trial.get(
                        "repair_region_policy", "connected_poses"),
                    "event_expected": trial.get("event", {}).get("time_seconds") is not None,
                    "event_applied": any(row.get("event_applied") for row in decisions),
                    "repair_committed": False, "proposal_count": 0,
                    "outcome": "no_proposal",
                    "static_control_drift_reference": static_drift_reference})
    artifacts.mkdir(parents=True, exist_ok=False)
    for split, kinds in grouped.items():
        for kind, values in kinds.items():
            write_jsonl(artifacts / f"{split}_{kind}.jsonl", values)
    return grouped


def metric(path):
    return json.loads(path.read_text()) if path.exists() else {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--skip-recording", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model-config", type=Path,
                        help="frozen diagnosis model used while recording repair trials")
    args = parser.parse_args()
    completed_audit = args.artifacts / "claim_audit.json"
    if completed_audit.exists():
        print(args.artifacts)
        return
    if args.artifacts.exists():
        suffix = __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S")
        preserved = args.artifacts.with_name(args.artifacts.name + f".incomplete_{suffix}")
        args.artifacts.rename(preserved)
        print(f"preserved incomplete artifacts at {preserved}", file=sys.stderr)
    manifest = json.loads(args.manifest.read_text())
    if args.dry_run:
        options = ["--dry-run"]
        if args.model_config:
            options.extend(["--model-config", args.model_config])
        command(ROOT / "scripts" / "localization_tools.py", "datasets", "run-trials",
                args.manifest, args.results, *options)
        return
    if not args.skip_recording:
        options = (["--model-config", args.model_config] if args.model_config else [])
        command(ROOT / "scripts" / "localization_tools.py", "datasets", "run-trials",
                args.manifest, args.results, *options)
    grouped = collect(manifest, args.results, args.artifacts)

    calibration_rows = [row for row in (grouped["train"]["observations"] +
                        grouped["train"]["decision_windows"])
                        if row.get("ablation", "proposed") == "proposed"]
    calibration_input = args.artifacts / "calibration.jsonl"
    write_jsonl(calibration_input, calibration_rows)
    proposed_decisions = [row for row in grouped["train"]["decision_windows"]
                          if row.get("ablation", "proposed") == "proposed"]
    write_jsonl(args.artifacts / "train_decision_windows_proposed.jsonl",
                proposed_decisions)
    calibrated_path = args.artifacts / "calibrated_models.yaml"
    if args.model_config:
        frozen = yaml.safe_load(args.model_config.read_text())
        calibrated_path.write_text(yaml.safe_dump(frozen, sort_keys=False))
    else:
        command(EVALUATION / "calibrate_models.py", calibration_input, calibrated_path)
    if not args.model_config:
        threshold_path = args.artifacts / "calibrated_thresholds.yaml"
        command(EVALUATION / "calibrate_thresholds.py",
                args.artifacts / "train_decision_windows_proposed.jsonl", threshold_path)
        calibrated = yaml.safe_load(calibrated_path.read_text())
        thresholds = yaml.safe_load(threshold_path.read_text())
        # Threshold calibration spans both the diagnostic producer and the
        # health estimator.  Merge every emitted ROS node section so the
        # backend candidate gate cannot silently remain at a different
        # boundary than the estimator classifier.
        for node_name, node_config in thresholds.items():
            calibrated.setdefault(node_name, {}).setdefault("ros__parameters", {}).update(
                node_config.get("ros__parameters", {}))
        calibrated_path.write_text(yaml.safe_dump(calibrated, sort_keys=False))
    calibrated = yaml.safe_load(calibrated_path.read_text())
    for split in grouped:
        grouped[split]["decision_windows"] = apply_calibrated_health(
            grouped[split]["decision_windows"], calibrated)
        grouped[split]["trajectory"] = annotate_trajectory_diagnosis(
            grouped[split]["trajectory"], grouped[split]["decision_windows"])
        write_jsonl(args.artifacts / f"{split}_decision_windows_proposed.jsonl",
                    grouped[split]["decision_windows"])
        write_jsonl(args.artifacts / f"{split}_trajectory.jsonl",
                    grouped[split]["trajectory"])
    add_diagnosis_baselines(grouped)
    for split in grouped:
        write_jsonl(args.artifacts / f"{split}_decision_windows.jsonl",
                    grouped[split]["decision_windows"])

    for split in ("validation", "test"):
        decisions = args.artifacts / f"{split}_decision_windows.jsonl"
        repairs = args.artifacts / f"{split}_repairs.jsonl"
        trajectories = args.artifacts / f"{split}_trajectory.jsonl"
        command(EVALUATION / "evaluate.py", decisions, "--output",
                args.artifacts / f"{split}_diagnosis_metrics.json",
                "--bootstrap-iterations", 10000)
        if rows(repairs):
            command(EVALUATION / "evaluate.py", repairs, "--output",
                    args.artifacts / f"{split}_repair_metrics.json",
                    "--bootstrap-iterations", 10000)
        if rows(trajectories):
            trajectory_metrics = args.artifacts / f"{split}_trajectory_metrics.json"
            command(EVALUATION / "evaluate.py", trajectories, "--output",
                    trajectory_metrics, "--bootstrap-iterations", 10000)
            add_phase_metrics(trajectory_metrics, rows(trajectories))

    diagnosis = metric(args.artifacts / "test_diagnosis_metrics.json")
    repair = metric(args.artifacts / "test_repair_metrics.json")
    trajectory = metric(args.artifacts / "test_trajectory_metrics.json")
    audit = {
        "schema_version": 3,
        "h1": {
            "moved_average_precision": diagnosis.get("moved_average_precision"),
            "false_alarms_per_hour": diagnosis.get("false_moved_alarms_per_simulated_hour"),
            "median_detection_revisits": diagnosis.get("detection_revisits_median"),
            "per_class_event_detection": diagnosis.get(
                "per_class_event_detection", {}),
            "false_alarm_gate": (diagnosis.get("false_moved_alarms_per_simulated_hour") is not None and
                                 diagnosis["false_moved_alarms_per_simulated_hour"] <= 1),
            "latency_gate": (diagnosis.get("detection_revisits_median") is not None and
                             diagnosis["detection_revisits_median"] <= 2),
            "paired_comparisons": diagnosis.get("paired_ablation_comparisons", {}),
            "event_coverage_rate": diagnosis.get("event_coverage_rate"),
            "event_coverage_gate": diagnosis.get("event_coverage_rate") == 1.0,
        },
        "h2": {"held_out_pixel_rmse_before_mean": repair.get("held_out_pixel_rmse_before_mean"),
               "held_out_pixel_rmse_after_mean": repair.get("held_out_pixel_rmse_after_mean"),
               "held_out_relative_reduction_mean": repair.get("held_out_relative_reduction_mean"),
               "unaffected_state_drift_rmse": repair.get("unaffected_state_drift_rmse"),
               "unaffected_state_drift_p95": repair.get("unaffected_state_drift_p95"),
               "static_control_drift_p95": repair.get("static_control_drift_p95"),
               "robot_ate_rmse": trajectory.get("ate_rmse"),
               "robot_orientation_rmse": trajectory.get("orientation_rmse"),
               "phase_ate_rmse": trajectory.get("phase_ate_rmse", {}),
               "recovery_improvement": trajectory.get("recovery_improvement"),
               "absolute_accuracy_nonworsening_rate":
                   repair.get("absolute_accuracy_nonworsening_rate"),
               "event_coverage_rate": repair.get("event_coverage_rate"),
               "event_coverage_gate": repair.get("event_coverage_rate") == 1.0,
               "strategy_map_metrics": repair.get("repair_strategies", {}),
               "region_policy_metrics": repair.get("repair_region_policies", {}),
               "paired_repair_comparisons": repair.get(
                   "paired_repair_comparisons", {})},
        "h3": {"localized_graph_fraction_mean": repair.get("localized_graph_fraction_mean"),
               "local_to_global_error_ratio_mean": repair.get("local_to_global_error_ratio_mean"),
               "local_to_global_runtime_ratio_mean": repair.get("local_to_global_runtime_ratio_mean")},
        "safety": {"false_repair_rate": repair.get("false_repair_rate"),
                   "gate": repair.get("false_repair_rate") == 0.0},
        "note": "H1 superiority and H2/H3 gates require paired comparator rows; null values do not pass."
    }
    intervals = repair.get("confidence_intervals", {})
    h2_interval = intervals.get("held_out_relative_reduction_mean", {})
    error_interval = intervals.get("local_to_global_error_ratio_mean", {})
    graph_interval = intervals.get("localized_graph_fraction_mean", {})
    runtime_interval = intervals.get("local_to_global_runtime_ratio_mean", {})
    audit["h2"]["held_out_improvement_gate"] = (
        h2_interval.get("lower_95") is not None and h2_interval["lower_95"] >= .10)
    audit["h2"]["unaffected_drift_gate"] = (
        audit["h2"]["unaffected_state_drift_p95"] is not None and
        audit["h2"]["static_control_drift_p95"] is not None and
        audit["h2"]["unaffected_state_drift_p95"] <=
        audit["h2"]["static_control_drift_p95"])
    audit["h2"]["localization_recovery_gate"] = (
        audit["h2"]["recovery_improvement"] is not None and
        audit["h2"]["recovery_improvement"] > 0.)
    audit["h2"]["absolute_accuracy_nonworsening_gate"] = (
        audit["h2"]["absolute_accuracy_nonworsening_rate"] == 1.0)
    diagnosis_methods = set(diagnosis.get("ablations", {}))
    repair_strategies = set(repair.get("repair_strategies", {}))
    region_policies = set(repair.get("repair_region_policies", {}))
    audit["baseline_coverage"] = {
        "diagnosis_methods_present": sorted(diagnosis_methods),
        "diagnosis_methods_missing": sorted(REQUIRED_DIAGNOSIS_METHODS - diagnosis_methods),
        "repair_strategies_present": sorted(repair_strategies),
        "repair_strategies_missing": sorted(REQUIRED_REPAIR_STRATEGIES - repair_strategies),
        "local_selection_policies_present": sorted(region_policies),
        "local_selection_policies_missing": sorted(
            REQUIRED_LOCAL_SELECTION_POLICIES - region_policies),
    }
    audit["baseline_coverage"]["gate"] = not any((
        audit["baseline_coverage"]["diagnosis_methods_missing"],
        audit["baseline_coverage"]["repair_strategies_missing"],
        audit["baseline_coverage"]["local_selection_policies_missing"]))
    audit["h3"]["error_gate"] = (
        error_interval.get("upper_95") is not None and error_interval["upper_95"] <= 1.05)
    audit["h3"]["graph_fraction_gate"] = (
        graph_interval.get("upper_95") is not None and graph_interval["upper_95"] <= .25)
    audit["h3"]["runtime_gate"] = (
        runtime_interval.get("upper_95") is not None and runtime_interval["upper_95"] <= .50)
    audit["h1"]["superiority_gate"] = bool(audit["h1"]["paired_comparisons"]) and all(
        value.get("superiority_gate") for value in audit["h1"]["paired_comparisons"].values())
    audit["claim_support"] = {
        "h1": audit["h1"]["superiority_gate"] and audit["h1"]["false_alarm_gate"] and
              audit["h1"]["latency_gate"] and audit["h1"]["event_coverage_gate"],
        "h2": audit["h2"]["held_out_improvement_gate"] and
              audit["h2"]["unaffected_drift_gate"] and
              audit["h2"]["localization_recovery_gate"] and
              audit["h2"]["absolute_accuracy_nonworsening_gate"] and
              audit["h2"]["event_coverage_gate"] and
              audit["baseline_coverage"]["gate"],
        "h3": audit["h3"]["error_gate"] and audit["h3"]["graph_fraction_gate"] and
              audit["h3"]["runtime_gate"],
        "safety": audit["safety"]["gate"]}
    (args.artifacts / "claim_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(args.artifacts)


if __name__ == "__main__":
    main()
