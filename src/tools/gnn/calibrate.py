#!/usr/bin/env python3
"""Fit validation-only class biases without changing learned representations."""

import argparse
import json
from pathlib import Path

import numpy as np

from common import CLASSES, NumpyGraphModel, softmax
from evaluate import graphs, metrics


def samples(dataset, model, split):
    logits, truth = [], []
    for graph in graphs(dataset, split):
        key = ("temporal_x" if model.artifact["architecture"].startswith("temporal_graphsage")
               else "x")
        logits.extend(model.logits(graph[key], graph["adjacency"]).tolist())
        truth.extend(graph["labels"])
    return np.asarray(logits), np.asarray(truth)


def summary(truth, logits, bias, temperature=1.):
    probabilities = softmax((logits + bias) / temperature)
    report = metrics(truth.tolist(), probabilities.argmax(1).tolist(), probabilities, [0.])
    report["accuracy"] = float(np.mean(probabilities.argmax(1) == truth))
    return report


def selection_statistics(truth, logits, bias, temperature=1.):
    """Vectorized validation objective used inside large calibration searches."""
    probabilities = softmax((logits + bias) / temperature)
    prediction = probabilities.argmax(1)
    confusion = np.bincount(
        truth * len(CLASSES) + prediction,
        minlength=len(CLASSES) ** 2).reshape(len(CLASSES), len(CLASSES))
    support = confusion.sum(1)
    predicted = confusion.sum(0)
    diagonal = np.diag(confusion)
    recalls = np.divide(diagonal, support, out=np.zeros_like(diagonal, dtype=float),
                        where=support > 0)
    precision = np.divide(diagonal, predicted,
                          out=np.zeros_like(diagonal, dtype=float), where=predicted > 0)
    f1 = np.divide(2. * precision * recalls, precision + recalls,
                   out=np.zeros_like(recalls), where=(precision + recalls) > 0)
    confidence = probabilities.max(1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = 0.
    correct = prediction == truth
    for index in range(10):
        mask = bins == index
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return {"accuracy": float(correct.mean()), "recalls": recalls,
            "macro_f1": float(f1[support > 0].mean()),
            "occlusion_f1": float(f1[CLASSES.index("occluded_or_degraded")]),
            "ece": float(ece)}


def calibrate(dataset, artifact, output, minimum_accuracy=.8, trials=30000, seed=17,
              minimum_healthy_recall=0., minimum_class_recall=0.,
              objective="macro_f1", maximum_ece=.10):
    model = NumpyGraphModel(artifact)
    logits, truth = samples(dataset, model, "validation")
    if not len(truth):
        raise ValueError("validation samples are required")
    support = np.bincount(truth, minlength=len(CLASSES))
    if minimum_class_recall > 0. and np.any(support == 0):
        missing = [CLASSES[index] for index, count in enumerate(support) if count == 0]
        raise ValueError(
            "minimum-class-recall calibration requires validation support for every class; "
            f"missing: {missing}")
    rng = np.random.default_rng(seed)
    candidates = [(np.zeros(len(CLASSES), dtype=np.float32), 1.)]
    # A common offset is irrelevant. Sample four relative log-prior corrections.
    candidates.extend((np.r_[rng.uniform(-3., 3., len(CLASSES) - 1), 0.]
                       .astype(np.float32), float(np.exp(rng.uniform(np.log(.25), np.log(4.)))))
                      for _ in range(trials))
    best = None
    for bias, temperature in candidates:
        statistics = selection_statistics(truth, logits, bias, temperature)
        recalls = statistics["recalls"][support > 0]
        feasible = (statistics["accuracy"] >= minimum_accuracy and
                    statistics["recalls"][0] >= minimum_healthy_recall and
                    np.all(recalls >= minimum_class_recall) and
                    statistics["ece"] <= maximum_ece)
        primary = (statistics["occlusion_f1"] if objective == "occlusion_f1"
                   else statistics["macro_f1"])
        secondary = (statistics["macro_f1"] if objective == "occlusion_f1"
                     else statistics["occlusion_f1"])
        key = (feasible, primary, secondary, statistics["accuracy"],
               -statistics["ece"], -float(np.linalg.norm(bias)))
        if best is None or key > best[0]:
            best = (key, bias, temperature)
    if not best[0][0]:
        raise ValueError("no calibration candidate satisfied every requested constraint")
    report = summary(truth, logits, best[1], best[2])
    payload = json.loads(Path(artifact).read_text())
    payload["calibration"] = {
        "method": "validation_random_search_class_bias_v1",
        "decision_bias": best[1].tolist(), "temperature": best[2],
        "minimum_accuracy": minimum_accuracy,
        "trials": trials, "seed": seed, "objective": objective,
        "constraints": {"minimum_accuracy": minimum_accuracy,
                        "minimum_healthy_recall": minimum_healthy_recall,
                        "minimum_class_recall": minimum_class_recall,
                        "maximum_ece": maximum_ece},
        "validation": report}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum-accuracy", type=float, default=.8)
    parser.add_argument("--trials", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--minimum-healthy-recall", type=float, default=0.)
    parser.add_argument("--minimum-class-recall", type=float, default=0.)
    parser.add_argument("--objective", choices=("macro_f1", "occlusion_f1"),
                        default="macro_f1")
    parser.add_argument("--maximum-ece", type=float, default=.10)
    args = parser.parse_args()
    print(json.dumps(calibrate(args.dataset, args.artifact, args.output,
                               args.minimum_accuracy, args.trials, args.seed,
                               args.minimum_healthy_recall,
                               args.minimum_class_recall,
                               args.objective, args.maximum_ece), indent=2))


if __name__ == "__main__":
    main()
