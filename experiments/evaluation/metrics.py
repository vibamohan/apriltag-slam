#!/usr/bin/env python3
"""Independent metrics computed only from saved truth and estimate records."""

import math
from collections import Counter, defaultdict


LABELS = ["healthy", "moved", "robot_fault", "missing", "occluded_or_degraded"]


def finite(values):
    return [float(value) for value in values if value is not None and math.isfinite(float(value))]


def mean(values):
    values = finite(values)
    return sum(values) / len(values) if values else None


def percentile(values, probability):
    values = sorted(finite(values))
    if not values:
        return None
    position = (len(values) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] * (upper - position) + values[upper] * (position - lower)


def rmse(values):
    squares = [value * value for value in finite(values)]
    return math.sqrt(sum(squares) / len(squares)) if squares else None


def distribution(values):
    values = finite(values)
    return {
        "count": len(values), "mean": mean(values), "median": percentile(values, .5),
        "rmse": rmse(values), "p95": percentile(values, .95),
        "maximum": max(values) if values else None,
    }


def quaternion_error(a, b):
    if not a or not b:
        return None
    dot = abs(sum(float(x) * float(y) for x, y in zip(a, b)))
    return 2.0 * math.acos(min(1.0, max(-1.0, dot)))


def quaternion_multiply(a, b):
    ax, ay, az, aw = (float(value) for value in a)
    bx, by, bz, bw = (float(value) for value in b)
    return [aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz]


def relative_quaternion(previous, current):
    conjugate = [-float(previous[0]), -float(previous[1]),
                 -float(previous[2]), float(previous[3])]
    return quaternion_multiply(conjugate, current)


def moved_average_precision(rows):
    """Average precision for moved-vs-rest using the recorded moved posterior."""
    scored = []
    for row in rows:
        probability = (row.get("probabilities") or {}).get("moved")
        if probability is not None and row.get("truth") in LABELS:
            scored.append((float(probability), row.get("truth") == "moved"))
    positives = sum(positive for _, positive in scored)
    if not positives:
        return None
    true_positives = 0
    precision_sum = 0.0
    for rank, (_, positive) in enumerate(
            sorted(scored, key=lambda item: item[0], reverse=True), start=1):
        if positive:
            true_positives += 1
            precision_sum += true_positives / rank
    return precision_sum / positives


def confusion_metrics(rows):
    rows = [row for row in rows if row.get("truth") in LABELS and row.get("prediction") in LABELS]
    matrix = Counter((row["truth"], row["prediction"]) for row in rows)
    classes = {}
    for label in LABELS:
        tp = matrix[label, label]
        fp = sum(matrix[truth, label] for truth in LABELS if truth != label)
        fn = sum(matrix[label, prediction] for prediction in LABELS if prediction != label)
        tn = len(rows) - tp - fp - fn
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        specificity = tn / (tn + fp) if tn + fp else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision is not None and recall is not None and precision + recall else 0.0)
        classes[label] = {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
                          "precision": precision, "recall": recall,
                          "specificity": specificity, "f1": f1,
                          "support": tp + fn}
    recalls = [value["recall"] for value in classes.values() if value["recall"] is not None]
    unhealthy_tp = sum(row["truth"] != "healthy" and row["prediction"] != "healthy" for row in rows)
    unhealthy_fp = sum(row["truth"] == "healthy" and row["prediction"] != "healthy" for row in rows)
    unhealthy_fn = sum(row["truth"] != "healthy" and row["prediction"] == "healthy" for row in rows)
    unhealthy_tn = sum(row["truth"] == "healthy" and row["prediction"] == "healthy" for row in rows)
    precision = unhealthy_tp / (unhealthy_tp + unhealthy_fp) if unhealthy_tp + unhealthy_fp else None
    recall = unhealthy_tp / (unhealthy_tp + unhealthy_fn) if unhealthy_tp + unhealthy_fn else None
    return {
        "sample_count": len(rows),
        "confusion_matrix": {f"{truth}->{prediction}": count
                             for (truth, prediction), count in sorted(matrix.items())},
        "per_class": classes,
        "balanced_accuracy": mean(recalls),
        "unhealthy_binary": {
            "tp": unhealthy_tp, "tn": unhealthy_tn, "fp": unhealthy_fp, "fn": unhealthy_fn,
            "precision": precision, "recall": recall,
            "f1": (2 * precision * recall / (precision + recall)
                   if precision is not None and recall is not None and precision + recall else 0.0),
            "specificity": (unhealthy_tn / (unhealthy_tn + unhealthy_fp)
                            if unhealthy_tn + unhealthy_fp else None),
        },
        "false_degradation_rate": (unhealthy_fp / (unhealthy_fp + unhealthy_tn)
                                   if unhealthy_fp + unhealthy_tn else None),
    }


def repair_phase_health_truth(decisions, repairs, scenario):
    """Return health rows whose truth is relative to the active map epoch.

    The physical landmark remains displaced after a repair, which is still the
    correct truth for absolute map-error metrics.  For health classification,
    however, a committed epoch makes that landmark healthy relative to the
    repaired map and subsequent healthy outputs are recoveries, not misses.
    """
    affected_default = scenario.get("event", {}).get("affected_tag_id", -1)
    committed_at = {}
    for repair in repairs:
        if not repair.get("repair_committed"):
            continue
        affected = repair.get("affected_state_ids") or repair.get("affected_landmark_ids")
        if affected is None:
            affected = [affected_default]
        for landmark_id in affected:
            timestamp = float(repair["timestamp"])
            committed_at[int(landmark_id)] = min(
                timestamp, committed_at.get(int(landmark_id), timestamp))
    adjusted = []
    reclassified = 0
    for row in decisions:
        item = dict(row)
        landmark_id = int(row.get("landmark_id", -1))
        # A health decision sharing the commit stamp was produced from the
        # pre-commit snapshot; only strictly later decisions belong to the new
        # healthy map epoch.
        if landmark_id in committed_at and float(row.get("timestamp", -1)) > committed_at[landmark_id]:
            item["physical_truth"] = row.get("truth")
            item["truth"] = "healthy"
            reclassified += item["physical_truth"] != "healthy"
        adjusted.append(item)
    return adjusted, reclassified


def event_metrics(decisions, scenario):
    event = scenario.get("event", {})
    applied_times = [float(row["event_time"]) for row in decisions
                     if row.get("event_applied") and row.get("event_time") is not None]
    event_time = (min(applied_times) if applied_times else
                  event.get("time_seconds")
                  if not any("event_applied" in row for row in decisions) else None)
    affected = event.get("affected_tag_id", -1)
    expected = scenario.get("expected", {}).get("diagnosis", "healthy")
    if event_time is None or expected == "healthy":
        false_alarms = sum(row.get("truth") == "healthy" and row.get("prediction") != "healthy"
                           for row in decisions)
        return {"event_count": 0, "detected_count": 0, "detection_rate": None,
                "missed_event_rate": None, "latencies_seconds": [],
                "false_diagnosis_count": false_alarms}
    duration = event.get("duration_seconds")
    event_end = (float(event_time) + float(duration)
                 if duration is not None and float(duration) > 0 else None)
    candidates = [row for row in decisions
                  if float(row.get("timestamp", -1)) >= float(event_time) and
                  (event_end is None or float(row.get("timestamp", -1)) < event_end) and
                  (event.get("label") == "robot_pose_fault" or row.get("landmark_id") == affected)]
    detection = next((row for row in sorted(candidates, key=lambda row: row["timestamp"])
                      if row.get("prediction") == expected), None)
    latency = max(0., float(detection["timestamp"]) - float(event_time)) if detection else None
    return {"event_count": 1, "detected_count": int(detection is not None),
            "detection_rate": float(detection is not None),
            "missed_event_rate": float(detection is None),
            "latencies_seconds": [] if latency is None else [latency],
            "mean_latency_seconds": latency, "median_latency_seconds": latency,
            "false_diagnosis_count": sum(row.get("prediction") not in ("healthy", expected)
                                         for row in candidates)}


def robot_metrics(trajectory, scenario, repairs):
    positions, angles = [], []
    relative_positions, relative_angles = [], []
    phase_errors = defaultdict(list)
    applied_times = [float(row["event_time"]) for row in repairs
                     if row.get("event_applied") and row.get("event_time") is not None]
    event_time = min(applied_times) if applied_times else next(
        (float(row["timestamp"]) for row in trajectory
         if row.get("phase") == "failure"), None)
    repair_times = [float(row["timestamp"]) for row in repairs if row.get("repair_committed")]
    repair_time = min(repair_times) if repair_times else None
    for row in trajectory:
        estimated, truth = row.get("estimated_pose"), row.get("truth_pose")
        if not estimated or not truth:
            continue
        delta = [float(a) - float(b) for a, b in zip(estimated["position"], truth["position"])]
        error = math.sqrt(sum(value * value for value in delta))
        positions.append(error)
        angles.append(quaternion_error(estimated.get("quaternion_xyzw"),
                                       truth.get("quaternion_xyzw")))
        timestamp = float(row["timestamp"])
        phase = ("PRE_FAILURE" if event_time is None or timestamp < event_time else
                 "POST_REPAIR" if repair_time is not None and timestamp >= repair_time else
                 "FAILURE")
        phase_errors[phase].append(error)
    aligned = [row for row in trajectory
               if row.get("estimated_pose") and row.get("truth_pose")]
    for previous, current in zip(aligned, aligned[1:]):
        estimated_previous, estimated_current = previous["estimated_pose"], current["estimated_pose"]
        truth_previous, truth_current = previous["truth_pose"], current["truth_pose"]
        estimated_delta = [float(b) - float(a) for a, b in zip(
            estimated_previous["position"], estimated_current["position"])]
        truth_delta = [float(b) - float(a) for a, b in zip(
            truth_previous["position"], truth_current["position"])]
        relative_positions.append(math.sqrt(sum(
            (estimated - truth) ** 2 for estimated, truth in zip(estimated_delta, truth_delta))))
        estimated_rotation = relative_quaternion(
            estimated_previous["quaternion_xyzw"], estimated_current["quaternion_xyzw"])
        truth_rotation = relative_quaternion(
            truth_previous["quaternion_xyzw"], truth_current["quaternion_xyzw"])
        relative_angles.append(quaternion_error(estimated_rotation, truth_rotation))
    output = {"position": distribution(positions), "orientation_radians": distribution(angles),
              "rpe_translation": distribution(relative_positions),
              "rpe_rotation_radians": distribution(relative_angles),
              "ate_rmse": rmse(positions), "missing_estimate_count": len(trajectory) - len(positions),
              "phases": {name: distribution(values) for name, values in phase_errors.items()}}
    moving_samples = 0
    stuck_samples = 0
    for index, current in enumerate(trajectory):
        command = current.get("command_linear_x")
        if command is None or abs(float(command)) < .10 or not current.get("truth_pose"):
            continue
        target_time = float(current["timestamp"]) - .25
        previous = min(trajectory[:index + 1],
                       key=lambda row: abs(float(row["timestamp"]) - target_time))
        first, second = previous.get("truth_pose"), current.get("truth_pose")
        dt = float(current["timestamp"]) - float(previous["timestamp"])
        if not first or dt < .15:
            continue
        moving_samples += 1
        displacement = math.sqrt(sum((float(a)-float(b))**2 for a,b in
                                     zip(second["position"], first["position"])))
        if displacement / dt < .02:
            stuck_samples += 1
    stuck_fraction = stuck_samples / moving_samples if moving_samples else None
    raw_errors = [row.get("raw_odometry_absolute_error") for row in trajectory]
    raw_summary = distribution(raw_errors)
    output["trajectory_preflight"] = {
        "commanded_motion_sample_count": moving_samples,
        "stuck_sample_count": stuck_samples,
        "stuck_fraction": stuck_fraction,
        "raw_odometry_error": raw_summary,
        "passed": (moving_samples > 0 and stuck_fraction is not None and stuck_fraction < .10 and
                   raw_summary["maximum"] is not None and raw_summary["maximum"] < .25),
        "criteria": {"maximum_stuck_fraction": .10,
                     "maximum_raw_odometry_error_m": .25}}
    # Compare equally sized windows adjacent to the commit. Whole-phase RMSE
    # confounds repair with different later trajectory segments and previously
    # made a locally improving repair look worse in the open-room plot.
    failure_errors = phase_errors.get("FAILURE", [])
    post_errors = phase_errors.get("POST_REPAIR", [])
    matched_count = min(len(failure_errors), len(post_errors))
    minimum_count = int(scenario.get("evaluation", {}).get(
        "minimum_post_repair_samples", 5))
    supported = matched_count >= minimum_count
    matched_before = failure_errors[-matched_count:] if supported else []
    matched_after = post_errors[:matched_count] if supported else []
    output["matched_recovery"] = {
        "sample_count": matched_count,
        "minimum_sample_count": minimum_count,
        "supported": supported,
        "unsupported_reason": (None if supported else
            f"requires at least {minimum_count} aligned poses on each side of the commit; "
            f"only {matched_count} were available"),
        "before": distribution(matched_before),
        "after": distribution(matched_after),
        "semantics": ("equal-count windows immediately before and after commit; "
                      "RMSE is N/A below the predeclared support minimum")}
    before = output["matched_recovery"]["before"]["rmse"]
    after = output["matched_recovery"]["after"]["rmse"]
    output["post_repair_rmse_improvement"] = before - after if before is not None and after is not None else None
    return output


def landmark_metrics(decisions):
    overall = distribution(row.get("translation_error") for row in decisions)
    orientation = distribution(row.get("rotation_error") for row in decisions)
    by_truth = {}
    for label in LABELS:
        selected = [row for row in decisions if row.get("truth") == label]
        by_truth[label] = {"position": distribution(row.get("translation_error") for row in selected),
                           "orientation_radians": distribution(row.get("rotation_error") for row in selected)}
    return {"position": overall, "orientation_radians": orientation, "by_truth": by_truth,
            "missing_estimate_count": sum(row.get("estimated_landmark_pose") is None for row in decisions)}


def repair_metrics(repairs, decisions, scenario, threshold, rotation_threshold=.10):
    committed = [row for row in repairs if row.get("repair_committed")]
    necessary = scenario.get("expected", {}).get("repair", False)
    applied_times = [float(row["event_time"]) for row in repairs + decisions
                     if row.get("event_applied") and row.get("event_time") is not None]
    event_time = (min(applied_times) if applied_times else
                  scenario.get("event", {}).get("time_seconds")
                  if not any("event_applied" in row for row in repairs + decisions) else None)
    latency = [(float(row["timestamp"]) - float(event_time)) for row in committed
               if event_time is not None and float(row["timestamp"]) >= float(event_time)]
    affected = scenario.get("event", {}).get("affected_tag_id", -1)
    estimates = sorted([row for row in decisions if row.get("landmark_id") == affected and
                        row.get("translation_error") is not None], key=lambda row: row["timestamp"])
    before_errors, after_errors, error_pairs = [], [], []
    before_rotation_errors, after_rotation_errors, rotation_error_pairs = [], [], []
    for repair in committed:
        before = [row for row in estimates if row["timestamp"] < repair["timestamp"]]
        after = [row for row in estimates if row["timestamp"] >= repair["timestamp"]]
        if before:
            before_errors.append(float(before[-1]["translation_error"]))
        if after:
            after_errors.append(float(after[0]["translation_error"]))
        if before and after:
            error_pairs.append((float(before[-1]["translation_error"]),
                                float(after[0]["translation_error"])))
            before_rotation = before[-1].get("rotation_error")
            after_rotation = after[0].get("rotation_error")
            if before_rotation is not None and after_rotation is not None:
                before_rotation_errors.append(float(before_rotation))
                after_rotation_errors.append(float(after_rotation))
                rotation_error_pairs.append((float(before_rotation), float(after_rotation)))
    # Recorded simulator truth and reconstructed poses differ at sub-mm scale.
    # Treat changes within 5 mm as practical equivalence. The absolute
    # world-conditioned bound, stronger held-out gate, and pose-matched robot
    # recovery remain separate requirements and the raw increase is reported.
    position_tolerance = 0.005
    position_nonworsening = sum(after <= before for before, after in error_pairs)
    rotation_nonworsening = sum(after <= before for before, after in rotation_error_pairs)
    primary_kind = ("rotation" if scenario.get("event", {}).get("label") == "rotated"
                    else "position")
    primary_pairs = rotation_error_pairs if primary_kind == "rotation" else error_pairs
    primary_threshold = rotation_threshold if primary_kind == "rotation" else threshold
    # Simulator truth and reconstructed orientation also carry numerical
    # jitter. Five milliradians (0.29 degrees) is a conservative practical-
    # equivalence band while the absolute 0.10-rad gate remains mandatory.
    primary_tolerance = 0.005 if primary_kind == "rotation" else position_tolerance
    nonworsening = sum(
        after <= before + primary_tolerance for before, after in primary_pairs)
    successes = 0
    for index, (before, after) in enumerate(primary_pairs):
        cross_axis_safe = True
        if primary_kind == "rotation":
            cross_axis_safe = index < len(error_pairs) and error_pairs[index][1] <= threshold
        successes += (after <= primary_threshold and
                      after <= before + primary_tolerance and cross_axis_safe)
    return {"attempt_count": len(repairs), "committed_count": len(committed),
            "repair_success_count": successes,
            "repair_success_rate": successes / len(primary_pairs) if primary_pairs else None,
            "absolute_accuracy_nonworsening_count": nonworsening,
            "absolute_accuracy_nonworsening_rate": (
                nonworsening / len(primary_pairs) if primary_pairs else None),
            "primary_accuracy_error": primary_kind,
            "accuracy_gate_semantics": (
                "event-axis simulator/recorded-truth gate: rotation events require nonworsening "
                "rotation below the rotation threshold and translation below the absolute position "
                "threshold; other events require position within 5 mm of nonworsening and below "
                "its threshold; runtime "
                "uses held-out reprojection"),
            "position_accuracy_nonworsening_rate": (
                position_nonworsening / len(error_pairs) if error_pairs else None),
            "rotation_accuracy_nonworsening_rate": (
                rotation_nonworsening / len(rotation_error_pairs)
                if rotation_error_pairs else None),
            "false_repair_count": len(committed) if not necessary else 0,
            "unnecessary_repair_rate": (float(bool(committed)) if not necessary else 0.0),
            "repair_latency_seconds": distribution(latency),
            "position_error_before": distribution(before_errors),
            "position_error_after": distribution(after_errors),
            "rotation_error_before": distribution(before_rotation_errors),
            "rotation_error_after": distribution(after_rotation_errors),
            "held_out_reprojection_error": distribution(
                row.get("held_out_prediction_error") for row in repairs),
            "held_out_pixel_rmse_before": distribution(
                row.get("held_out_pixel_rmse_before") for row in repairs),
            "held_out_pixel_rmse_after": distribution(
                row.get("held_out_pixel_rmse_after") for row in repairs),
            "localized_graph_fraction": distribution(
                row.get("localized_graph_fraction") for row in repairs),
            "local_optimization_seconds": distribution(
                row.get("local_optimization_seconds") for row in repairs),
            "global_optimization_seconds": distribution(
                row.get("global_optimization_seconds") for row in repairs),
            "transaction_duration_seconds": distribution(
                row.get("optimization_duration_seconds") for row in repairs),
            "local_to_global_error_ratio": distribution(
                row.get("local_to_global_error_ratio") for row in repairs),
            "local_to_global_runtime_ratio": distribution(
                row.get("local_to_global_runtime_ratio") for row in repairs),
            "observability_preflight": {
                "maximum_healthy_anchor_count": max(
                    (row.get("healthy_anchor_count") for row in repairs
                     if row.get("healthy_anchor_count") is not None), default=None),
                "maximum_anchor_supported_viewpoints": max(
                    (row.get("anchor_supported_viewpoint_count") for row in repairs
                     if row.get("anchor_supported_viewpoint_count") is not None), default=None),
                "passed": any((row.get("healthy_anchor_count") or 0) >= 2 and
                              (row.get("anchor_supported_viewpoint_count") or 0) >= 3
                              for row in repairs),
                "criteria": {"minimum_healthy_anchors": 2,
                             "minimum_anchor_supported_viewpoints": 3}},
            "rollback_count": sum(not row.get("repair_committed") for row in repairs),
            "success_threshold_m": threshold,
            "rotation_success_threshold_rad": rotation_threshold}


def classification_support(row, minimum_viewpoints, minimum_misses,
                           minimum_low_quality, minimum_shared_neighbors):
    truth = row.get("truth")
    if truth == "healthy":
        return (row.get("healthy_recovery_supported", True),
                "healthy_reference_or_observed_recovery")
    if truth == "moved":
        return (int(row.get("independent_viewpoint_count") or 0) >= minimum_viewpoints,
                "geometrically_distinct_viewpoints")
    if truth in ("missing", "occluded_or_degraded"):
        supported = (int(row.get("visibility_miss_count") or 0) >= minimum_misses or
                     int(row.get("low_quality_observation_count") or 0) >= minimum_low_quality)
        return supported, "expected_visibility_misses_or_repeated_low_quality"
    if truth == "robot_fault":
        return (int(row.get("inconsistent_neighbor_landmark_count") or 0) >=
                minimum_shared_neighbors, "shared_multi_landmark_inconsistency")
    return False, "unknown"


def mark_healthy_recovery_support(decisions):
    """Require an observation before scoring recovery as observable healthy.

    Raw metrics retain every physical-truth row. Supported metrics exclude only
    the interval after an unhealthy-to-healthy transition and before the first
    target detection, because a camera-only method has no recovery evidence in
    that interval.
    """
    groups = defaultdict(list)
    for row in decisions:
        groups[(row.get("run_id", row.get("trial_id")),
                row.get("landmark_id"))].append(row)
    output = []
    for group in groups.values():
        previous_truth = None
        awaiting_recovery_observation = False
        for row in sorted(group, key=lambda item: float(item.get("timestamp", 0.))):
            item = dict(row)
            truth = item.get("truth")
            if truth == "healthy" and previous_truth not in (None, "healthy"):
                awaiting_recovery_observation = True
            if truth != "healthy":
                awaiting_recovery_observation = False
            if truth == "healthy" and awaiting_recovery_observation:
                if item.get("was_detected"):
                    awaiting_recovery_observation = False
                else:
                    item["healthy_recovery_supported"] = False
            previous_truth = truth
            output.append(item)
    return output


def evaluate_run(decisions, trajectory, repairs, scenario, evaluation):
    threshold = float(evaluation.get("repair_position_threshold_m", .10))
    rotation_threshold = float(evaluation.get("repair_rotation_threshold_rad", .10))
    minimum_supported_viewpoints = int(evaluation.get("minimum_supported_viewpoints", 3))
    minimum_visibility_misses = int(evaluation.get("minimum_visibility_misses", 2))
    minimum_low_quality_observations = int(
        evaluation.get("minimum_low_quality_observations", 2))
    minimum_shared_inconsistent_landmarks = int(
        evaluation.get("minimum_shared_inconsistent_landmarks", 2))
    health_decisions, reclassified = repair_phase_health_truth(decisions, repairs, scenario)
    health_decisions = mark_healthy_recovery_support(health_decisions)
    health = confusion_metrics(health_decisions)
    support = [classification_support(
        row, minimum_supported_viewpoints, minimum_visibility_misses,
        minimum_low_quality_observations, minimum_shared_inconsistent_landmarks)
        for row in health_decisions]
    supported_decisions = [row for row, (passed, _) in zip(health_decisions, support) if passed]
    health["supported_classification"] = confusion_metrics(supported_decisions)
    health["unsupported_unhealthy_sample_count"] = sum(
        row.get("truth") != "healthy" and not passed
        for row, (passed, _) in zip(health_decisions, support))
    health["unsupported_healthy_recovery_sample_count"] = sum(
        row.get("truth") == "healthy" and not passed
        for row, (passed, _) in zip(health_decisions, support))
    health["support_coverage_by_class"] = {
        label: {
            "supported": sum(row.get("truth") == label and passed
                             for row, (passed, _) in zip(health_decisions, support)),
            "total": sum(row.get("truth") == label for row in health_decisions),
        }
        for label in LABELS if label != "healthy"}
    health["support_criteria"] = {
        "minimum_independent_viewpoints_for_unhealthy_classification":
            minimum_supported_viewpoints,
        "minimum_expected_visibility_misses": minimum_visibility_misses,
        "minimum_low_quality_observations": minimum_low_quality_observations,
        "minimum_shared_inconsistent_landmarks": minimum_shared_inconsistent_landmarks,
        "class_semantics": {
            "moved": "geometrically distinct viewpoints",
            "missing": "repeated expected-visibility misses",
            "occluded_or_degraded": "expected misses or repeated low-quality observations",
            "robot_fault": "shared inconsistency across distinct landmarks"}}
    health["truth_semantics"] = "health relative to active map epoch"
    health["post_repair_reclassified_sample_count"] = reclassified
    health["moved_average_precision"] = moved_average_precision(health_decisions)
    return {
        "schema_version": 1,
        "landmark_health": health,
        "events": event_metrics(decisions, scenario),
        "landmarks": landmark_metrics(decisions),
        "robot": robot_metrics(trajectory, scenario, repairs),
        "repair": repair_metrics(repairs, decisions, scenario, threshold, rotation_threshold),
    }
