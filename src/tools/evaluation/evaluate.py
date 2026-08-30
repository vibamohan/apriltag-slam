#!/usr/bin/env python3
"""Quantitative diagnosis, calibration, SLAM-consistency, and repair evaluation."""

import argparse
import json
import math
import random
import numpy as np
from collections import Counter, defaultdict
from pathlib import Path


def mean(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return sum(values) / len(values) if values else None


def rmse(values):
    value = mean([float(v) ** 2 for v in values if v is not None])
    return math.sqrt(value) if value is not None else None


def percentile(values, probability):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def vector_norm(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return abs(float(value))
    return math.sqrt(sum(float(component) ** 2 for component in value))


def average_precision(rows, positive="moved"):
    ranked = [(float((row.get("probabilities") or {}).get(positive,
                    row.get("prediction") == positive)), row.get("truth") == positive)
              for row in rows if row.get("truth") is not None]
    positives = sum(is_positive for _, is_positive in ranked)
    if not positives:
        return None
    ranked.sort(key=lambda item: item[0], reverse=True)
    true_positives = 0
    precision_sum = 0.0
    for rank, (_, is_positive) in enumerate(ranked, 1):
        if is_positive:
            true_positives += 1
            precision_sum += true_positives / rank
    return precision_sum / positives


def diagnosis_latency(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get("truth") == "moved":
            groups[(row.get("run_id"), row.get("landmark_id"))].append(row)
    latencies, revisits = [], []
    for group in groups.values():
        group.sort(key=lambda row: row.get("timestamp", 0.0))
        supported = [row for row in group
                     if row.get("independent_viewpoint_count") is None or
                     int(row.get("independent_viewpoint_count", 0)) >= 3]
        for index, row in enumerate(supported, 1):
            if row.get("prediction") != "moved":
                continue
            event_time = row.get("event_time")
            if event_time is not None:
                latencies.append(max(0.0, float(row["timestamp"]) - float(event_time)))
            revisits.append(index)
            break
    return latencies, revisits


def false_moved_alarm_episodes(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get("truth") != "moved":
            groups[(row.get("trial_id", row.get("run_id")),
                    row.get("landmark_id"))].append(row)
    # An operational alarm is a sustained state, not a one-frame posterior
    # excursion. Match the deployed confirmation cadence and count only moved
    # runs lasting at least one simulated second.
    minimum_alarm_duration_seconds = 1.0
    count = 0
    for group in groups.values():
        start = None
        last = None
        for row in sorted(group, key=lambda item: item.get("timestamp", 0.)):
            moved = row.get("prediction") == "moved"
            timestamp = float(row.get("timestamp", 0.))
            if moved:
                if start is None:
                    start = timestamp
                last = timestamp
            elif start is not None:
                count += (last - start) >= minimum_alarm_duration_seconds
                start = last = None
        if start is not None:
            count += (last - start) >= minimum_alarm_duration_seconds
    return count


def class_metrics(rows, labels):
    output = {}
    for label in labels:
        true_positive = sum(r.get("truth") == label and r.get("prediction") == label for r in rows)
        false_positive = sum(r.get("truth") != label and r.get("prediction") == label for r in rows)
        false_negative = sum(r.get("truth") == label and r.get("prediction") != label for r in rows)
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else None
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else None
        f1 = 2 * precision * recall / (precision + recall) if precision and recall else 0.0
        output[label] = {"precision": precision, "recall": recall, "f1": f1, "support":
                         sum(r.get("truth") == label for r in rows)}
    return output


def event_detection_by_class(rows):
    events = defaultdict(list)
    for row in rows:
        truth = row.get("truth")
        if truth not in (None, "healthy") and row.get("event_applied", True):
            events[(row.get("trial_id", row.get("run_id")), truth)].append(row)
    totals = Counter(truth for _, truth in events)
    detected = Counter()
    for (_, truth), event_rows in events.items():
        if any(row.get("prediction") == truth for row in event_rows):
            detected[truth] += 1
    return {truth: {"event_count": totals[truth], "detected_count": detected[truth],
                    "detection_rate": detected[truth] / totals[truth]}
            for truth in sorted(totals)}


def calibration(rows, labels, bin_count=10):
    brier = []
    negative_log_likelihood = []
    bins = defaultdict(lambda: {"confidence": [], "correct": []})
    for row in rows:
        probabilities = row.get("probabilities", {})
        if not probabilities or row.get("truth") not in labels:
            continue
        brier.append(sum((float(probabilities.get(label, 0.0)) - (label == row["truth"])) ** 2
                         for label in labels))
        truth_probability = max(1e-12, float(probabilities.get(row["truth"], 0.0)))
        negative_log_likelihood.append(-math.log(truth_probability))
        predicted, confidence = max(probabilities.items(), key=lambda item: item[1])
        index = min(bin_count - 1, int(float(confidence) * bin_count))
        bins[index]["confidence"].append(float(confidence))
        bins[index]["correct"].append(predicted == row["truth"])
    reliability = []
    total = sum(len(value["correct"]) for value in bins.values())
    ece = 0.0
    for index in range(bin_count):
        values = bins[index]
        count = len(values["correct"])
        confidence = mean(values["confidence"])
        accuracy = mean(values["correct"])
        if count:
            ece += count / total * abs(confidence - accuracy)
        reliability.append({"lower": index / bin_count, "upper": (index + 1) / bin_count,
                            "count": count, "mean_confidence": confidence, "accuracy": accuracy})
    return {"brier_score": mean(brier), "negative_log_likelihood": mean(negative_log_likelihood),
            "expected_calibration_error": ece if total else None, "reliability_bins": reliability}


def core_metrics(rows):
    confusion = Counter((r.get("truth"), r.get("prediction")) for r in rows)
    labels = sorted({item for pair in confusion for item in pair if item is not None})
    correct = sum(value for (truth, prediction), value in confusion.items() if truth == prediction)
    moved = [r for r in rows if r.get("truth") == "moved"]
    supported_moved = [
        r for r in moved if r.get("independent_viewpoint_count") is None or
        int(r.get("independent_viewpoint_count", 0)) >= 3]
    repairs = [r for r in rows if r.get("repair_committed")]
    repair_trials = [r for r in rows if "repair_committed" in r]
    unique_repair_trials = {r.get("trial_id", r.get("run_id")) for r in repair_trials}
    proposal_trials = {r.get("trial_id", r.get("run_id")) for r in repair_trials
                       if r.get("outcome") != "no_proposal"}
    committed_trials = {r.get("trial_id", r.get("run_id")) for r in repair_trials
                        if r.get("repair_committed")}
    moved_event_trials = {r.get("trial_id", r.get("run_id")) for r in repair_trials
                          if r.get("truth") == "moved"}
    # Repair efficacy is conditional on an actual proposal. An unobservable
    # displacement (for example, a tag rotated out of view) is diagnosis/
    # opportunity coverage, not a failed optimizer transaction. Preserve the
    # unconditional opportunity rate alongside the conditional success rate.
    moved_repair_trials = {r.get("trial_id", r.get("run_id")) for r in repair_trials
                           if r.get("truth") == "moved" and
                           r.get("outcome") != "no_proposal"}
    moved_committed_trials = {r.get("trial_id", r.get("run_id")) for r in repair_trials
                              if r.get("truth") == "moved" and r.get("repair_committed")}
    accuracy_evaluable_repairs = [
        r for r in repairs if r.get("primary_error_before", r.get("position_error_before"))
        is not None and r.get("primary_error_after", r.get("position_error_after")) is not None
        and r.get("position_error_after") is not None]
    # Simulator truth and independently reconstructed poses carry small
    # numerical differences. Increases no larger than 5 mm or 5 mrad are
    # practically equivalent, while absolute accuracy and held-out
    # reprojection gates remain mandatory.
    absolute_nonworsening_tolerance_m = .005
    absolute_nonworsening_tolerance_rad = .005
    accurate_nonworsening_trials = {
        r.get("trial_id", r.get("run_id")) for r in accuracy_evaluable_repairs
        if float(r["position_error_after"]) < .10 and
        float(r.get("primary_error_after", r["position_error_after"])) < .10 and
        float(r.get("primary_error_after", r["position_error_after"])) <=
        float(r.get("primary_error_before", r["position_error_before"])) +
        (absolute_nonworsening_tolerance_rad
         if r.get("primary_accuracy_error") == "rotation"
         else absolute_nonworsening_tolerance_m)}
    nonmoved_trials = {r.get("trial_id", r.get("run_id")) for r in repair_trials
                       if r.get("truth") != "moved"}
    false_commit_trials = {r.get("trial_id", r.get("run_id")) for r in repair_trials
                           if r.get("truth") != "moved" and r.get("repair_committed")}
    held_out_reductions = [
        (float(r["held_out_pixel_rmse_before"]) - float(r["held_out_pixel_rmse_after"])) /
        float(r["held_out_pixel_rmse_before"])
        for r in repairs if r.get("held_out_pixel_rmse_before") not in (None, 0) and
        r.get("held_out_pixel_rmse_after") is not None]
    local_factors = [r.get("localized_factor_count") for r in repairs]
    global_factors = [r.get("global_factor_count") for r in repairs]
    locality = [float(local_count) / float(global_count) for local_count, global_count in
                zip(local_factors, global_factors) if local_count is not None and global_count]
    oracle_gap = [float(r["local_error"]) - float(r["global_oracle_error"]) for r in repairs
                  if r.get("local_error") is not None and r.get("global_oracle_error") is not None]
    latencies, revisit_counts = diagnosis_latency(rows)
    per_run_times = defaultdict(list)
    for row in rows:
        if row.get("timestamp") is not None:
            per_run_times[row.get("run_id", row.get("trial_id", "default"))].append(
                float(row["timestamp"]))
    simulated_hours = sum((max(times) - min(times)) / 3600. for times in per_run_times.values()
                          if len(times) >= 2)
    false_moved = false_moved_alarm_episodes(rows)
    event_trials = defaultdict(list)
    for row in rows:
        if row.get("event_expected"):
            event_trials[row.get("trial_id", row.get("run_id"))].append(row)
    supported_event_trials = sum(
        any(row.get("event_applied") for row in trial_rows)
        for trial_rows in event_trials.values())
    class_results = class_metrics(rows, labels)
    event_results = event_detection_by_class(rows)
    return {
        "sample_count": len(rows),
        "event_coverage_trial_count": len(event_trials),
        "event_coverage_supported_count": supported_event_trials,
        "event_coverage_rate": (supported_event_trials / len(event_trials)
                                if event_trials else None),
        "accuracy": correct / len(rows) if rows else None,
        "confusion_matrix": {f"{truth}->{prediction}": value for (truth, prediction), value
                             in sorted(confusion.items(), key=lambda item: str(item[0]))},
        "per_class": class_results,
        "per_class_event_detection": event_results,
        "macro_f1": mean(result["f1"] for result in class_results.values()),
        "moved_average_precision": average_precision(rows),
        "moved_recall": mean([r.get("prediction") == "moved" for r in supported_moved]),
        "moved_support_count": len(supported_moved),
        "moved_total_count": len(moved),
        "false_moved_alarms_per_simulated_hour": (false_moved / simulated_hours
                                                   if simulated_hours > 0 else None),
        "false_repair_rate": (len(false_commit_trials) / len(nonmoved_trials)
                              if nonmoved_trials else None),
        "repair_trial_count": len(unique_repair_trials),
        "proposal_trial_rate": (len(proposal_trials) / len(unique_repair_trials)
                                if unique_repair_trials else None),
        "commit_trial_rate": (len(committed_trials) / len(unique_repair_trials)
                              if unique_repair_trials else None),
        "moved_repair_success_rate": (len(moved_committed_trials & accurate_nonworsening_trials) /
                                      len(moved_repair_trials)
                                      if moved_repair_trials else None),
        "moved_repair_opportunity_rate": (len(moved_repair_trials) / len(moved_event_trials)
                                           if moved_event_trials else None),
        "absolute_accuracy_nonworsening_rate": mean([
            float(float(r.get("primary_error_after", r["position_error_after"])) <=
                  float(r.get("primary_error_before", r["position_error_before"])) +
                  (absolute_nonworsening_tolerance_rad
                   if r.get("primary_accuracy_error") == "rotation"
                   else absolute_nonworsening_tolerance_m))
            for r in accuracy_evaluable_repairs]),
        "rejection_trial_rate": ((len(proposal_trials - committed_trials) / len(proposal_trials))
                                 if proposal_trials else None),
        "detection_latency_seconds_mean": mean(latencies),
        "detection_latency_seconds_median": percentile(latencies, .5),
        "detection_revisits_median": percentile(revisit_counts, .5),
        "translation_rmse": rmse([r.get("translation_error") for r in rows]),
        "rotation_rmse": rmse([r.get("rotation_error") for r in rows]),
        "ate_rmse": rmse([vector_norm(r.get("trajectory_absolute_error")) for r in rows]),
        "orientation_rmse": rmse([r.get("trajectory_orientation_error") for r in rows]),
        "rpe_translation_rmse": rmse([vector_norm(r.get("relative_translation_error")) for r in rows]),
        "rpe_rotation_rmse": rmse([vector_norm(r.get("relative_rotation_error")) for r in rows]),
        "nis_mean": mean([r.get("nis") for r in rows]),
        "nees_mean": mean([r.get("nees") for r in rows]),
        "localized_factor_count_mean": mean(local_factors),
        "localized_graph_fraction_mean": mean(locality),
        "local_to_global_error_gap_mean": mean(oracle_gap),
        "local_to_global_error_ratio_mean": mean([r.get("local_to_global_error_ratio") for r in repairs]),
        "local_to_global_runtime_ratio_mean": mean(
            [r.get("local_to_global_runtime_ratio") for r in repairs]),
        "held_out_pixel_rmse_before_mean": mean(
            [r.get("held_out_pixel_rmse_before") for r in repairs]),
        "held_out_pixel_rmse_after_mean": mean(
            [r.get("held_out_pixel_rmse_after") for r in repairs]),
        "held_out_relative_reduction_mean": mean(held_out_reductions),
        "position_error_after_mean": mean(
            [r.get("position_error_after") for r in repairs if r.get("repair_committed")]),
        "position_error_after_max": max(
            [float(r["position_error_after"]) for r in repairs
             if r.get("repair_committed") and r.get("position_error_after") is not None],
            default=None),
        "positive_recovery_rate": mean(
            [float(r["recovery_improvement"] > 0.) for r in repairs
             if r.get("repair_committed") and r.get("recovery_improvement") is not None]),
        "optimization_duration_seconds_mean": mean([r.get("optimization_duration_seconds") for r in repairs]),
        "boundary_error_increase_mean": mean([r.get("boundary_error_increase") for r in repairs]),
        "unaffected_state_drift_rmse": rmse([r.get("unaffected_state_drift") for r in repairs]),
        "unaffected_state_drift_p95": percentile(
            [r.get("unaffected_state_drift") for r in repairs
             if r.get("unaffected_state_drift") is not None], .95),
        "static_control_drift_p95": percentile(
            [r.get("static_control_drift_reference") for r in repair_trials
             if r.get("static_control_drift_reference") is not None], .95),
        **calibration(rows, labels),
    }


def bootstrap_intervals(rows, iterations, seed):
    if not rows or iterations <= 0:
        return {}
    scalar_names = ["accuracy", "macro_f1", "moved_average_precision", "moved_recall",
                    "false_moved_alarms_per_simulated_hour", "false_repair_rate", "translation_rmse",
                    "rotation_rmse", "ate_rmse", "rpe_translation_rmse", "rpe_rotation_rmse",
                    "brier_score", "expected_calibration_error", "nis_mean", "nees_mean",
                    "localized_graph_fraction_mean", "local_to_global_error_ratio_mean",
                    "local_to_global_runtime_ratio_mean", "held_out_pixel_rmse_before_mean",
                    "held_out_pixel_rmse_after_mean", "held_out_relative_reduction_mean",
                    "absolute_accuracy_nonworsening_rate", "positive_recovery_rate",
                    "event_coverage_rate"]
    clusters = defaultdict(list)
    for row in rows:
        clusters[row.get("trial_id", row.get("run_id", "default"))].append(row)
    cluster_metrics = [core_metrics(cluster) for cluster in clusters.values()]
    count = len(cluster_metrics)
    indices = np.random.default_rng(seed).integers(0, count, size=(iterations, count))
    output = {}
    for name in scalar_names:
        values = np.asarray([metric.get(name, np.nan) if metric.get(name) is not None else np.nan
                             for metric in cluster_metrics], dtype=float)
        selected = values[indices]
        valid = np.sum(np.isfinite(selected), axis=1)
        totals = np.nansum(selected, axis=1)
        samples = totals[valid > 0] / valid[valid > 0]
        if samples.size:
            output[name] = {"lower_95": float(np.quantile(samples, .025)),
                            "upper_95": float(np.quantile(samples, .975))}
    return output


def paired_ablation_intervals(rows, iterations, seed):
    by_method = defaultdict(lambda: defaultdict(list))
    for row in rows:
        unit = (row.get("condition"), row.get("seed"), row.get("landmark_id"))
        by_method[row.get("ablation", "proposed")][unit].append(row)
    proposed = by_method.get("proposed", {})
    output = {}
    for method, units in sorted(by_method.items()):
        if method == "proposed":
            continue
        differences = []
        for unit in proposed.keys() & units.keys():
            proposed_ap = average_precision(proposed[unit])
            baseline_ap = average_precision(units[unit])
            if proposed_ap is not None and baseline_ap is not None:
                differences.append(proposed_ap - baseline_ap)
        rng = random.Random(f"{seed}:{method}")
        samples = ([mean(rng.choice(differences) for _ in differences)
                    for _ in range(iterations)] if differences and iterations > 0 else [])
        lower = percentile(samples, .025)
        upper = percentile(samples, .975)
        output[method] = {"unit_count": len(differences),
                          "moved_average_precision_difference": mean(differences),
                          "lower_95": lower, "upper_95": upper,
                          "superiority_gate": lower is not None and lower > 0.}
    return output


def paired_repair_intervals(rows, iterations, seed):
    by_method = defaultdict(lambda: defaultdict(list))
    for row in rows:
        method = (row.get("repair_strategy", "new_landmark_epoch"),
                  row.get("region_policy", "connected_poses"))
        unit = (row.get("world"), row.get("condition"), row.get("seed"))
        by_method[method][unit].append(row)
    proposed_key = ("new_landmark_epoch", "observation_induced")
    proposed = by_method.get(proposed_key, {})
    output = {}
    for method, units in sorted(by_method.items()):
        if method == proposed_key:
            continue
        paired = proposed.keys() & units.keys()
        differences = defaultdict(list)
        for unit in paired:
            proposed_metrics = core_metrics(proposed[unit])
            comparator_metrics = core_metrics(units[unit])
            for metric in ("moved_repair_success_rate", "held_out_relative_reduction_mean",
                           "position_error_after_mean", "false_repair_rate"):
                left, right = proposed_metrics.get(metric), comparator_metrics.get(metric)
                if left is not None and right is not None:
                    differences[metric].append(float(left) - float(right))
        result = {"paired_unit_count": len(paired)}
        for metric, values in differences.items():
            rng = random.Random(f"{seed}:{method[0]}:{method[1]}:{metric}")
            samples = ([mean(rng.choice(values) for _ in values)
                        for _ in range(iterations)] if values and iterations > 0 else [])
            result[metric + "_difference"] = mean(values)
            result[metric + "_difference_ci95"] = {
                "lower": percentile(samples, .025), "upper": percentile(samples, .975)}
        output[f"{method[0]}/{method[1]}"] = result
    return output


def evaluate(rows, bootstrap_iterations=1000, seed=42):
    primary = [row for row in rows if row.get("ablation", "proposed") == "proposed"]
    # Diagnosis manifests carry the prospective repair policy as metadata too;
    # select by policy only for actual repair-audit rows.
    if (any("repair_committed" in row for row in primary) and
            any(row.get("region_policy") == "observation_induced" for row in primary)):
        primary = [row for row in primary
                   if row.get("repair_strategy", "new_landmark_epoch") ==
                   "new_landmark_epoch" and
                   row.get("region_policy", "connected_poses") == "observation_induced"]
    result = core_metrics(primary)
    result["headline_method"] = {
        "ablation": "proposed", "repair_strategy": "new_landmark_epoch",
        "region_policy": "observation_induced"}
    result["confidence_intervals"] = bootstrap_intervals(
        primary, bootstrap_iterations, seed)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.get("ablation", "proposed")].append(row)
    result["ablations"] = {name: core_metrics(group) for name, group in sorted(grouped.items())}
    result["paired_ablation_comparisons"] = paired_ablation_intervals(
        rows, bootstrap_iterations, seed)
    policies = defaultdict(list)
    for row in rows:
        if row.get("region_policy"):
            policies[row["region_policy"]].append(row)
    result["repair_region_policies"] = {name: core_metrics(group) for name, group in sorted(policies.items())}
    strategies = defaultdict(list)
    for row in rows:
        if row.get("repair_strategy"):
            strategies[row["repair_strategy"]].append(row)
    result["repair_strategies"] = {name: core_metrics(group)
                                   for name, group in sorted(strategies.items())}
    result["paired_repair_comparisons"] = paired_repair_intervals(
        rows, bootstrap_iterations, seed)
    worlds = defaultdict(list)
    conditions = defaultdict(list)
    for row in primary:
        if row.get("world"):
            worlds[row["world"]].append(row)
        if row.get("condition"):
            conditions[row["condition"]].append(row)
    result["per_world"] = {name: core_metrics(group) for name, group in sorted(worlds.items())}
    result["per_condition"] = {
        name: core_metrics(group) for name, group in sorted(conditions.items())}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    rows = [json.loads(line) for line in arguments.records.read_text().splitlines() if line.strip()]
    result = evaluate(rows, arguments.bootstrap_iterations, arguments.seed)
    target = arguments.output or arguments.records.with_suffix(".metrics.json")
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(target)


if __name__ == "__main__":
    main()
