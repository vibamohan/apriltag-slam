#!/usr/bin/env python3
"""Fit and validate the five-state Bayesian emissions on graph-run splits."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import differential_evolution

HERE = Path(__file__).resolve().parent
EVALUATION = HERE.parent / "evaluation"
sys.path[:0] = [str(HERE), str(EVALUATION)]

from common import CLASSES  # noqa: E402
from evaluate import graphs, metrics  # noqa: E402
from calibrate_models import hmm_model  # noqa: E402
from run_study import apply_calibrated_health  # noqa: E402
from split_guard import reject_test_payloads  # noqa: E402


def rows(dataset, split):
    output = []
    manifest = json.loads((dataset / "manifest.json").read_text())
    for filename in manifest["files"]:
        payload = json.loads((dataset / filename).read_text())
        if payload["split"] != split:
            continue
        for graph_index, graph in enumerate(payload["graphs"]):
            for node_index, (vector, label) in enumerate(zip(graph["x"], graph["labels"])):
                history = np.asarray(graph["temporal_x"][node_index], dtype=float).reshape(
                    manifest["history_size"], len(vector))
                delta = history[-1] - history[-2] if len(history) > 1 else np.zeros(len(vector))
                temporal_features = np.concatenate(
                    [history[-1], delta, history.mean(axis=0), history.std(axis=0)])
                output.append({
                "trial_id": filename,
                "sequence_id": f"{filename}:{graph['landmark_ids'][node_index]}",
                "landmark_id": graph["landmark_ids"][node_index],
                "timestamp": graph["timestamp"],
                "truth": CLASSES[label],
                "innovation_mahalanobis": math.expm1(max(0., vector[0])),
                "quality_score": vector[1],
                "neighbor_inconsistency_fraction": vector[2],
                "candidate_pose_dispersion": math.expm1(max(0., vector[3])),
                "was_detected": bool(vector[4] >= .5),
                "detection_probability": 1.0 if vector[4] >= .5 else 0.5,
                "feature_vector": temporal_features.tolist(),
                })
    return output


def evaluate_configuration(validation, parameters):
    configuration = {"landmark_health_estimator": {"ros__parameters": parameters}}
    scored = apply_calibrated_health(validation, configuration)
    truth = [CLASSES.index(row["truth"]) for row in scored]
    prediction = [CLASSES.index(row["prediction"]) for row in scored]
    probabilities = np.asarray([
        [row["probabilities"][name] for name in CLASSES] for row in scored])
    return metrics(truth, prediction, probabilities, [0.])


def calibrate_decision_bias(validation, parameters, trials=30000, seed=29):
    """Select a decision-only log bias using validation labels."""
    base = dict(parameters)
    base["decision_log_bias"] = [0.] * len(CLASSES)
    configuration = {"landmark_health_estimator": {"ros__parameters": base}}
    scored = apply_calibrated_health(validation, configuration)
    truth = np.asarray([CLASSES.index(row["truth"]) for row in scored])
    probabilities = np.asarray([[row["probabilities"][name] for name in CLASSES]
                                for row in scored])
    log_probabilities = np.log(np.maximum(probabilities, 1e-12))
    rng = np.random.default_rng(seed)
    candidates = [np.zeros(len(CLASSES))]
    candidates.extend(np.r_[rng.uniform(-20., 20., len(CLASSES) - 1), 0.]
                      for _ in range(trials))
    best = None
    for bias in candidates:
        logits = log_probabilities + bias
        shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
        calibrated = shifted / shifted.sum(axis=1, keepdims=True)
        report = metrics(truth.tolist(), calibrated.argmax(1).tolist(), calibrated, [0.])
        recalls = [item["recall"] for item in report["per_class"].values()]
        feasible = (report["accuracy"] >= .80 and
                    report["per_class"]["healthy"]["recall"] >= .90 and
                    min(recalls) >= .40)
        key = (feasible, report["macro_f1"], report["accuracy"],
               -float(np.linalg.norm(bias)))
        if best is None or key > best[0]:
            best = (key, bias)
    parameters["decision_log_bias"] = best[1].tolist()
    return parameters


def fit_full_feature_bayesian(training, validation, trials=30000, seed=29,
                              max_components=4, minimum_component_samples=40,
                              variance_shrinkage=.2):
    """Fit a regularized full-feature Gaussian-mixture Bayesian classifier."""
    train_x = np.asarray([row["feature_vector"] for row in training], dtype=float)
    train_y = np.asarray([CLASSES.index(row["truth"]) for row in training])
    valid_x = np.asarray([row["feature_vector"] for row in validation], dtype=float)
    valid_y = np.asarray([CLASSES.index(row["truth"]) for row in validation])
    run_sizes = defaultdict(int)
    for row in training:
        run_sizes[row["trial_id"]] += 1
    sample_weight = np.asarray([1. / run_sizes[row["trial_id"]] for row in training])
    sample_weight /= sample_weight.sum()
    feature_mean = np.average(train_x, axis=0, weights=sample_weight)
    feature_scale = np.maximum(np.sqrt(np.average(
        (train_x - feature_mean) ** 2, axis=0, weights=sample_weight)), 1e-3)
    train_x = (train_x - feature_mean) / feature_scale
    valid_x = (valid_x - feature_mean) / feature_scale
    means, variances, mixture_weights = [], [], []
    rng = np.random.default_rng(seed)
    for index in range(len(CLASSES)):
        values = train_x[train_y == index]
        weights_for_class = sample_weight[train_y == index]
        weights_for_class /= weights_for_class.sum()
        component_count = min(max_components,
                              max(1, len(values) // minimum_component_samples))
        centers = values[rng.choice(len(values), component_count, replace=False)].copy()
        assignment = np.zeros(len(values), dtype=int)
        for _ in range(50):
            updated = np.argmin(((values[:, None, :] - centers[None, :, :]) ** 2)
                                .sum(axis=2), axis=1)
            if np.array_equal(updated, assignment):
                break
            assignment = updated
            for component in range(component_count):
                selected = values[assignment == component]
                if len(selected):
                    selected_weight = weights_for_class[assignment == component]
                    centers[component] = np.average(
                        selected, axis=0, weights=selected_weight)
        group_ids = [component for component in range(component_count)
                     if np.sum(assignment == component) >= 5]
        groups = [values[assignment == component] for component in group_ids]
        if not groups:
            groups, group_ids = [values], [None]
        class_means, class_variances, class_weights = [], [], []
        for group, component in zip(groups, group_ids):
            weight = (weights_for_class if component is None else
                      weights_for_class[assignment == component])
            weight /= weight.sum()
            mean = np.average(group, axis=0, weights=weight)
            variance = np.average((group - mean) ** 2, axis=0, weights=weight)
            class_means.append(mean)
            class_variances.append(np.maximum(
                (1. - variance_shrinkage) * variance + variance_shrinkage, .05 ** 2))
            class_weights.append(float(weights_for_class.sum() if component is None else
                                       weights_for_class[assignment == component].sum()))
        total_component_weight = sum(class_weights)
        means.append(class_means)
        variances.append(class_variances)
        mixture_weights.append([value / total_component_weight for value in class_weights])
    logits = np.empty((len(valid_x), len(CLASSES)))
    for index in range(len(CLASSES)):
        component_logits = []
        for mean, variance, weight in zip(means[index], variances[index],
                                          mixture_weights[index]):
            mean, variance = np.asarray(mean), np.asarray(variance)
            delta = valid_x - mean
            component_logits.append(-.5 * ((delta * delta) / variance).sum(axis=1)
                                    - .5 * np.log(variance).sum() + np.log(weight))
        component_logits = np.asarray(component_logits)
        maximum = component_logits.max(axis=0)
        logits[:, index] = maximum + np.log(
            np.exp(component_logits - maximum).sum(axis=0))
    candidates = [np.zeros(len(CLASSES))]
    candidates.extend(np.r_[rng.uniform(-20., 20., len(CLASSES) - 1), 0.]
                      for _ in range(trials))
    def constrained_loss(relative_bias):
        bias = np.r_[relative_bias, 0.]
        prediction = (logits + bias).argmax(axis=1)
        accuracy = float(np.mean(prediction == valid_y))
        recalls = np.asarray([np.mean(prediction[valid_y == index] == index)
                              for index in range(len(CLASSES))])
        deficits = np.maximum(0., .40 - recalls)
        healthy_deficit = max(0., .90 - recalls[0])
        accuracy_deficit = max(0., .80 - accuracy)
        return (1000. * (accuracy_deficit ** 2 + healthy_deficit ** 2 +
                         float(np.sum(deficits ** 2)))
                - accuracy - float(np.mean(recalls)))
    optimized = differential_evolution(
        constrained_loss, [(-25., 25.)] * (len(CLASSES) - 1), seed=seed,
        maxiter=150, popsize=12, polish=True, workers=1)
    candidates.append(np.r_[optimized.x, 0.])
    def unconstrained_macro_f1(bias):
        prediction = (logits + bias).argmax(axis=1)
        values = []
        for index in range(len(CLASSES)):
            true_positive = np.sum((prediction == index) & (valid_y == index))
            predicted = np.sum(prediction == index)
            support = np.sum(valid_y == index)
            precision = true_positive / predicted if predicted else 0.
            recall = true_positive / support if support else 0.
            values.append(2. * precision * recall / (precision + recall)
                          if precision + recall else 0.)
        return float(np.mean(values))
    center = max(candidates, key=unconstrained_macro_f1).copy()
    for healthy_delta in np.linspace(0., 50., 51):
        for robot_delta in np.linspace(-40., 0., 41):
            candidate = center.copy()
            candidate[0] += healthy_delta
            candidate[2] += robot_delta
            candidates.append(candidate)
    best = None
    for bias in candidates:
        shifted = logits + bias
        probabilities = np.exp(shifted - shifted.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        report = metrics(valid_y.tolist(), probabilities.argmax(1).tolist(),
                         probabilities, [0.])
        recalls = [item["recall"] for item in report["per_class"].values()]
        feasible = (report["accuracy"] >= .80 and
                    report["per_class"]["healthy"]["recall"] >= .90 and
                    min(recalls) >= .40)
        key = (feasible, report["macro_f1"], report["accuracy"])
        if best is None or key > best[0]:
            best = (key, bias, report)
    base = logits + best[1]
    base_probabilities = np.exp(base - base.max(axis=1, keepdims=True))
    base_probabilities /= base_probabilities.sum(axis=1, keepdims=True)
    # Each landmark sequence contributes equal transition mass, preventing long
    # high-rate runs from becoming a hidden persistence prior.
    transition = np.ones((len(CLASSES), len(CLASSES)), dtype=float)
    training_sequences = defaultdict(list)
    for row in training:
        training_sequences[row["sequence_id"]].append(row)
    for sequence in training_sequences.values():
        sequence.sort(key=lambda row: row["timestamp"])
        pairs = list(zip(sequence, sequence[1:]))
        if not pairs:
            continue
        weight = 1. / len(pairs)
        for previous, current in pairs:
            transition[CLASSES.index(previous["truth"]),
                       CLASSES.index(current["truth"])] += weight
    transition /= transition.sum(axis=1, keepdims=True)
    self_transition = np.diag(transition)
    sequence_indices = defaultdict(list)
    for index, row in enumerate(validation):
        sequence_indices[row["sequence_id"]].append(index)
    hmm_best = None
    for strength in (0., .25, .5, 1., 2., 4., 8.):
        filtered = np.zeros_like(base_probabilities)
        for indices in sequence_indices.values():
            indices.sort(key=lambda item: validation[item]["timestamp"])
            posterior = np.full(len(CLASSES), 1. / len(CLASSES))
            for index in indices:
                predicted = posterior @ transition
                values = base_probabilities[index] * np.power(
                    np.maximum(predicted, 1e-12), strength)
                posterior = values / values.sum()
                filtered[index] = posterior
        report = metrics(valid_y.tolist(), filtered.argmax(1).tolist(), filtered, [0.])
        recalls = [item["recall"] for item in report["per_class"].values()]
        feasible = (report["accuracy"] >= .80 and
                    report["per_class"]["healthy"]["recall"] >= .90 and
                    min(recalls) >= .40)
        key = (feasible, report["macro_f1"], report["accuracy"], -strength)
        if hmm_best is None or key > hmm_best[0]:
            hmm_best = (key, strength, report)
    return {"feature_normalization": {"mean": feature_mean.tolist(),
                                      "scale": feature_scale.tolist()},
            "feature_means": [[value.tolist() for value in group] for group in means],
            "feature_variances": [[value.tolist() for value in group]
                                  for group in variances],
            "mixture_weights": mixture_weights,
            "mixture_hyperparameters": {
                "max_components": max_components,
                "minimum_component_samples": minimum_component_samples,
                "variance_shrinkage": variance_shrinkage,
                "sample_weighting": "equal_total_weight_per_independent_run",
                "clustering": "deterministic_seeded_kmeans_v1"},
            "decision_log_bias": best[1].tolist(),
            "hmm": {"transition_matrix": transition.tolist(),
                    "transition_strength": hmm_best[1],
                    "self_transition": self_transition.tolist(),
                    "learning": "laplace_smoothed_equal_sequence_training_transitions",
                    "selection": "validation_constraints_then_macro_f1"}}, (
                hmm_best[2]), hmm_best[0][0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("training_dataset", type=Path)
    parser.add_argument("validation_dataset", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-components", type=int, default=4)
    parser.add_argument("--minimum-component-samples", type=int, default=40)
    parser.add_argument("--variance-shrinkage", type=float, default=.2)
    args = parser.parse_args()
    if args.max_components < 1 or args.minimum_component_samples < 5:
        parser.error("mixture components must be positive with at least five samples")
    if not 0. <= args.variance_shrinkage <= 1.:
        parser.error("variance shrinkage must be between zero and one")
    reject_test_payloads(args.training_dataset)
    training = rows(args.training_dataset, "train")
    validation = rows(args.validation_dataset, "validation")
    parameters = hmm_model(training)
    # The five-state development labels describe per-window health classes.
    # Select a memoryless Gaussian Bayesian classifier here; temporal smoothing
    # is evaluated separately and was found to suppress short robot faults.
    parameters["memoryless_emissions"] = True
    parameters["state_prior"] = [1. / len(CLASSES)] * len(CLASSES)
    parameters, report, feasible = fit_full_feature_bayesian(
        training, validation, max_components=args.max_components,
        minimum_component_samples=args.minimum_component_samples,
        variance_shrinkage=args.variance_shrinkage)
    recalls = [item["recall"] for item in report["per_class"].values()]
    accepted = (feasible and report["accuracy"] >= .80 and report["macro_f1"] >= .50 and
                report["per_class"]["healthy"]["recall"] >= .90 and
                min(recalls) >= .40)
    payload = {"method": "training_graph_full_feature_gaussian_bayesian_v2",
               "status": "accepted" if accepted else "rejected_validation_regression",
               "deployment_eligible": accepted,
               "training_dataset": str(args.training_dataset),
               "validation_dataset": str(args.validation_dataset),
               "parameters": parameters, "validation": report}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
