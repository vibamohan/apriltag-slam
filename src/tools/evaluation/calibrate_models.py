#!/usr/bin/env python3
"""Fit deployable observation-covariance and HMM parameters from labeled JSONL."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml


STATES = ["healthy", "moved", "robot_fault", "missing", "occluded_or_degraded"]
EVIDENCE_UPDATE_PERIOD_SECONDS = 0.1
STATE_ALIASES = {
    "static": "healthy",
    "translated": "moved",
    "rotated": "moved",
    "robot_pose_fault": "robot_fault",
    "removed": "missing",
    "occluded": "occluded_or_degraded",
    "degraded": "occluded_or_degraded",
}


def canonical_state(value):
    return STATE_ALIASES.get(value, value)


def features(row):
    return [
        1.0,
        math.log1p(max(0.0, row["range"])),
        abs(row.get("incidence_angle", 0.0)),
        1.0 / math.sqrt(max(1.0, row["projected_area"])),
        1.0 / max(1.0, row["detection_margin"]),
        1.0 / max(0.001, row.get("blur_score", 1.0)),
        abs(row.get("illumination_score", 0.5) - 0.5) * 2.0,
        1.0 - min(1.0, max(0.0, row.get("visible_fraction", 1.0))),
    ]


def ridge(inputs, outputs, regularization=1e-3):
    inputs = np.asarray(inputs, dtype=float)
    outputs = np.asarray(outputs, dtype=float)
    penalty = np.eye(inputs.shape[1]) * regularization
    penalty[0, 0] = 0.0
    return np.linalg.solve(inputs.T @ inputs + penalty, inputs.T @ outputs).tolist()


def component_log_variance(row, field):
    values = row[field]
    mean_squared_error = sum(value * value for value in values) / 3
    return math.log(max(1e-10, mean_squared_error))


def recorded_log_variance(row, start):
    """Return the producer's per-observation covariance target when recorded."""
    diagonal = row.get("measurement_covariance_diagonal")
    if not isinstance(diagonal, list) or len(diagonal) < start + 3:
        return None
    values = [float(value) for value in diagonal[start:start + 3]]
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        return None
    return math.log(max(1e-10, sum(values) / 3.0))


def covariance_model(rows):
    recorded = [
        row for row in rows
        if recorded_log_variance(row, 0) is not None
        and recorded_log_variance(row, 3) is not None
    ]
    legacy = [
        row
        for row in rows
        if row.get("translation_error_xyz") is not None
        and row.get("rotation_error_rpy") is not None
    ]
    # Global landmark error contains graph drift, event displacement, and
    # coupled optimization error; it is not a sensor covariance target.  New
    # study records preserve the producer's observation covariance, which can
    # be distilled against the recorded image-quality features without making
    # moved landmarks appear maximally uncertain.  Retain the legacy fallback
    # only for older datasets and compact unit fixtures.
    valid = recorded if len(recorded) >= 30 else legacy
    if len(valid) < 30:
        raise ValueError("at least 30 pose-error samples are required")

    inputs = [features(row) for row in valid]
    if valid is recorded:
        translation = [recorded_log_variance(row, 0) for row in valid]
        rotation = [recorded_log_variance(row, 3) for row in valid]
    else:
        translation = [component_log_variance(row, "translation_error_xyz") for row in valid]
        rotation = [component_log_variance(row, "rotation_error_rpy") for row in valid]
    return {
        "covariance_model_version": "calibrated_log_variance_v1",
        "translation_log_variance_coefficients": ridge(inputs, translation),
        "rotation_log_variance_coefficients": ridge(inputs, rotation),
    }


def number(value, default=0.0):
    return default if value is None else float(value)


def supported_innovation(row, residual_threshold=3.0, minimum_moved_viewpoints=3,
                         minimum_candidate_dispersion=.002,
                         maximum_candidate_dispersion=.015,
                         high_dispersion_residual_threshold=5.0,
                         maximum_target_local_neighbor_inconsistency=.725,
                         minimum_moved_translation=.035,
                         minimum_moved_rotation=.150):
    """Mirror the deployed target-local causal evidence gate."""
    innovation = number(row.get("innovation_mahalanobis"))
    if ("independent_viewpoint_count" not in row or
            "inconsistent_neighbor_landmark_count" not in row):
        # Backward compatibility for legacy labeled fixtures that predate the
        # causal diagnostic fields; current study records always contain them.
        return innovation
    viewpoints = int(number(row.get("independent_viewpoint_count")))
    inconsistent = int(number(row.get("inconsistent_neighbor_landmark_count")))
    neighbor_inconsistency = number(row.get("neighbor_inconsistency_fraction"))
    dispersion = number(row.get("candidate_pose_dispersion"))
    translation = number(row.get("candidate_reference_translation"))
    rotation = number(row.get("candidate_reference_rotation"))
    return innovation if (innovation > residual_threshold
                          and viewpoints >= minimum_moved_viewpoints
                          and dispersion >= minimum_candidate_dispersion
                          and (dispersion <= maximum_candidate_dispersion or
                               innovation > high_dispersion_residual_threshold)
                          and (translation >= minimum_moved_translation or
                               rotation >= minimum_moved_rotation)
                          and neighbor_inconsistency <
                          maximum_target_local_neighbor_inconsistency) else 0.0


def hmm_features(row):
    innovation = supported_innovation(row)
    inconsistent = int(number(row.get("inconsistent_neighbor_landmark_count")))
    neighbor = (min(1.0, max(0.0, number(row.get("neighbor_inconsistency_fraction"))))
                if inconsistent >= 1 else 0.0)
    was_detected = row.get("was_detected", row.get("innovation_mahalanobis") is not None)
    return [
        math.log1p(max(0.0, innovation)),
        min(1.0, number(row.get("quality_score"), 1.0)),
        neighbor,
        max(0.0, number(row.get("candidate_pose_dispersion"))),
        1.0 if was_detected else 0.0,
    ]


def hmm_model(rows):
    grouped = {state: [] for state in STATES}
    # Laplace smoothing prevents impossible recovery transitions.
    transitions = np.ones((len(STATES), len(STATES)), dtype=float)
    sequences = {}

    # Collapse host-dependent duplicate frames into a fixed simulated-time
    # cadence before fitting either emissions or transitions. Keep the latest
    # evidence in each bin so event boundaries are not shifted backward.
    resampled = {}
    for row in rows:
        sequence_id = row.get(
            "sequence_id",
            f"{row.get('trial_id', 'default')}:{row.get('landmark_id', 'all')}",
        )
        timestamp = number(row.get("timestamp"))
        time_bin = math.floor(timestamp / EVIDENCE_UPDATE_PERIOD_SECONDS + 1e-9)
        key = (sequence_id, time_bin)
        if key not in resampled or timestamp >= number(resampled[key].get("timestamp")):
            resampled[key] = row

    for row in resampled.values():
        state = canonical_state(row.get("truth"))
        if state in grouped and "innovation_mahalanobis" in row:
            emission = hmm_features(row)
            # Fault truth begins at the injected event, but the runtime state
            # cannot change until causal evidence is observable. Do not teach
            # the moved emission that pre-support zero evidence is diagnostic.
            if state != "moved" or emission[0] > 0.0:
                grouped[state].append(emission)
        sequence_id = row.get(
            "sequence_id",
            f"{row.get('trial_id', 'default')}:{row.get('landmark_id', 'all')}",
        )
        sequences.setdefault(sequence_id, []).append(row)

    for sequence in sequences.values():
        sequence.sort(key=lambda row: row.get("timestamp", 0))
        for previous, current in zip(sequence, sequence[1:]):
            previous_state = canonical_state(previous.get("truth"))
            current_state = canonical_state(current.get("truth"))
            if previous_state in STATES and current_state in STATES:
                transitions[STATES.index(previous_state), STATES.index(current_state)] += 1

    transitions /= transitions.sum(axis=1, keepdims=True)
    means = []
    stddevs = []
    for state in STATES:
        if len(grouped[state]) < 5:
            raise ValueError(f"at least 5 labeled emissions required for {state}")
        values = np.asarray(grouped[state], dtype=float)
        means.extend(values.mean(axis=0))
        stddevs.extend(np.maximum(values.std(axis=0, ddof=1), 0.05))

    return {
        "transition_matrix": transitions.reshape(-1).tolist(),
        "emission_feature_means": [float(value) for value in means],
        "emission_feature_stddevs": [float(value) for value in stddevs],
    }


def calibrate(rows):
    health = hmm_model(rows)
    # Freeze every runtime decision control in the model artifact rather than
    # silently inheriting executable defaults that could later change.
    health.update(
        {
            "minimum_repair_observations": 6,
            "post_repair_miss_grace_seconds": 10.0,
            "minimum_moved_viewpoints": 3,
            "minimum_moved_candidate_dispersion": 0.002,
            "minimum_moved_translation": 0.035,
            "minimum_moved_rotation": 0.150,
            "maximum_target_local_neighbor_inconsistency": 0.725,
            "maximum_single_neighbor_candidate_dispersion": 0.030,
            "residual_threshold": 3.0,
            "single_neighbor_residual_threshold": 5.0,
            "incoherent_candidate_residual_threshold": 22.0,
            "minimum_robot_fault_neighbor_inconsistency": 0.75,
            "minimum_robot_fault_neighbors": 2,
            "robot_fault_consensus_window_seconds": 0.2,
            "candidate_dominance_ratio": 1.15,
            "candidate_rotation_dominance_ratio": 1.50,
            "candidate_peer_memory_seconds": 3.0,
            "moved_latch_confirmation_count": 4,
            "maximum_unconfirmed_repair_neighbor_inconsistency": 0.10,
            "stable_candidate_window": 15,
            "stable_candidate_confirmation_count": 10,
            "maximum_stable_candidate_spread": 0.005,
            "minimum_stable_candidate_translation": 0.010,
            "minimum_stable_candidate_rotation": 0.020,
            "minimum_repair_translation": 0.12,
            "minimum_repair_rotation": 0.15,
            "confirmation_count": 3,
            "decision_probability": 0.9,
            "miss_grace_seconds": 2.0,
            "miss_update_period": 1.0,
            "miss_confirmation_count": 6,
            "missing_persistence_count": 12,
            "repair_boundary_moved_probability": 0.10,
            "evidence_update_period": EVIDENCE_UPDATE_PERIOD_SECONDS,
        }
    )
    return {
        "observation_manager": {"ros__parameters": covariance_model(rows)},
        "landmark_health_estimator": {"ros__parameters": health},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.records.read_text().splitlines() if line.strip()]
    args.output.write_text(yaml.safe_dump(calibrate(rows), sort_keys=False))


if __name__ == "__main__":
    main()
