#!/usr/bin/env python3
"""Fit conservative health thresholds from labeled static/fault JSONL records."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import yaml


def quantile(values, q):
    values = sorted(
        float(value)
        for value in values
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )
    if not values:
        raise ValueError("calibration set has no finite measurements")
    position = (len(values) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def calibrate(rows):
    healthy_rows = [row for row in rows if row["truth"] == "healthy"]
    if len(healthy_rows) < 20:
        raise ValueError("at least 20 static samples are required")
    # Healthy landmark anchors inside a mutated trial are not a healthy
    # residual control: a moved landmark (or robot-pose fault) perturbs shared
    # optimized poses and can give otherwise healthy anchors very large graph
    # residuals.  Pooling those coupled residuals inflated the Q2 threshold by
    # more than an order of magnitude and disabled runtime health detection.
    # Prefer trials whose manifest says no event is expected.  Keep the
    # all-healthy fallback for legacy calibration records that predate the
    # event metadata.
    control_rows = [
        row for row in healthy_rows
        if row.get("event_expected") is False
    ]
    if len(control_rows) >= 20:
        healthy_rows = control_rows
    finite_residuals = [
        value
        for value in (row.get("innovation_mahalanobis") for row in healthy_rows)
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    ]
    if len(finite_residuals) < 20:
        raise ValueError("at least 20 finite static residuals are required")
    # The deployed decision is temporal, while a pooled frame-level p99 is
    # dominated by isolated optimizer transients.  Calibrate the sustained
    # healthy baseline from one median per independent trial/landmark
    # sequence.  Retain the frame-level fallback for legacy records without
    # enough sequence identifiers.
    sequences = defaultdict(list)
    for row in healthy_rows:
        value = row.get("innovation_mahalanobis")
        if (row.get("trial_id") is None or row.get("landmark_id") is None or
                not isinstance(value, (int, float)) or isinstance(value, bool) or
                not math.isfinite(value)):
            continue
        sequences[(row["trial_id"], row["landmark_id"])].append(float(value))
    sequence_baselines = [quantile(values, .5) for values in sequences.values()
                          if len(values) >= 3]
    calibration_residuals = (sequence_baselines if len(sequence_baselines) >= 20
                             else finite_residuals)
    # Q11 disjoint replay separates sustained target-local evidence at the
    # versioned 3.0 boundary once material rotation is 0.15 rad and global
    # faults use cross-landmark consensus. Retain the healthy p99 guard while
    # allowing that causal separation instead of imposing the obsolete 12.0
    # floor that suppressed corridor motion.
    residual_threshold = max(3.0, quantile(calibration_residuals, 0.99))
    return {
        "slam_backend": {
            "ros__parameters": {
                # Candidate construction and health classification must use
                # the same fitted residual boundary.  Otherwise candidates
                # can be generated from evidence the estimator is configured
                # to call healthy (or vice versa).
                "health_candidate_residual_threshold": residual_threshold,
            }
        },
        "landmark_health_estimator": {
            "ros__parameters": {
                "residual_threshold": residual_threshold,
                # This is a coupled runtime safety control: the estimator
                # rejects a single-neighbor threshold that is not strictly
                # above the general residual threshold.  Freeze the same 5/3
                # separation used by the versioned defaults so a calibrated
                # override cannot make the node fail during launch.
                "single_neighbor_residual_threshold": max(5.0, residual_threshold * (5.0 / 3.0)),
                "incoherent_candidate_residual_threshold": 22.0,
                "confirmation_count": 4,
                "decision_probability": 0.9,
            }
        }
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
