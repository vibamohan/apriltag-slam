#!/usr/bin/env python3
"""Evaluate exported learned-health models on untouched graph splits."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from common import CLASSES, NumpyGraphModel


def graphs(dataset, split):
    manifest = json.loads((dataset / "manifest.json").read_text())
    output = []
    for name in manifest["files"]:
        payload = json.loads((dataset / name).read_text())
        if payload["split"] == split:
            output.extend(payload["graphs"])
    return output


def metrics(truth, prediction, probabilities, timings):
    if not truth:
        raise ValueError("evaluation split contains no labeled samples")
    confusion = Counter((CLASSES[a], CLASSES[b]) for a, b in zip(truth, prediction))
    per_class = {}
    for index, label in enumerate(CLASSES):
        tp = sum(a == index and b == index for a, b in zip(truth, prediction))
        fp = sum(a != index and b == index for a, b in zip(truth, prediction))
        fn = sum(a == index and b != index for a, b in zip(truth, prediction))
        support = sum(a == index for a in truth)
        precision = tp / (tp + fp) if tp + fp else (0.0 if support else None)
        recall = tp / (tp + fn) if tp + fn else None
        per_class[label] = {"support": sum(a == index for a in truth), "precision": precision,
                            "recall": recall, "f1": (2 * precision * recall / (precision + recall)
                            if precision is not None and recall is not None and precision + recall
                            else 0.0 if support else None)}
    f1s = [item["f1"] for item in per_class.values() if item["f1"] is not None]
    one_hot = np.eye(len(CLASSES), dtype=np.float32)[truth]
    confidence = probabilities.max(1)
    correct = np.asarray(truth) == np.asarray(prediction)
    bins = np.linspace(0., 1., 11)
    reliability = []
    for index, (low, high) in enumerate(zip(bins[:-1], bins[1:])):
        mask = ((confidence >= low) &
                ((confidence <= high) if index == len(bins) - 2 else (confidence < high)))
        reliability.append({"lower": float(low), "upper": float(high),
                            "count": int(mask.sum()),
                            "mean_confidence": float(confidence[mask].mean()) if mask.any() else None,
                            "accuracy": float(correct[mask].mean()) if mask.any() else None})
    ece = sum(item["count"] / len(truth) *
              abs(item["accuracy"] - item["mean_confidence"])
              for item in reliability if item["count"])
    return {"sample_count": len(truth),
            "accuracy": float(np.mean(np.asarray(truth) == np.asarray(prediction))),
            "macro_f1": float(np.mean(f1s)) if f1s else None,
            "per_class": per_class,
            "confusion_matrix": {f"{a}->{b}": value for (a, b), value in confusion.items()},
            "brier_score": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
            "expected_calibration_error": float(ece),
            "reliability_bins": reliability,
            "inference_ms": {"median": float(np.median(timings)),
                             "p95": float(np.percentile(timings, 95))}}


def evaluate(dataset, artifact, split="test"):
    model = NumpyGraphModel(artifact)
    truth, prediction, probabilities, timings = [], [], [], []
    for graph in graphs(dataset, split):
        key = ("temporal_x" if model.artifact["architecture"].startswith("temporal_graphsage")
               else "x")
        start = time.perf_counter()
        values = model.predict(graph[key], graph["adjacency"])
        timings.append((time.perf_counter() - start) * 1000.)
        truth.extend(graph["labels"])
        prediction.extend(values.argmax(1).tolist())
        probabilities.extend(values.tolist())
    return metrics(truth, prediction, np.asarray(probabilities), timings)


def evaluate_bayesian(dataset, split="test"):
    truth, prediction = [], []
    for graph in graphs(dataset, split):
        for expected, actual in zip(graph["labels"], graph.get("bayesian_labels", [])):
            if actual is not None:
                truth.append(expected)
                prediction.append(actual)
    probabilities = np.eye(len(CLASSES), dtype=np.float32)[prediction]
    result = metrics(truth, prediction, probabilities, [0.] * len(truth))
    result.pop("brier_score")
    result.pop("expected_calibration_error")
    result.pop("reliability_bins")
    result.pop("inference_ms")
    result["note"] = "recorded Bayesian decisions; runtime and calibrated probabilities not duplicated"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = {"bayesian": evaluate_bayesian(args.dataset, args.split)}
    result.update({path.parent.name: evaluate(args.dataset, path, args.split)
                   for path in args.models})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
