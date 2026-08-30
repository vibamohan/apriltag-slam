#!/usr/bin/env python3
"""Report validation errors and train/validation feature shift by world."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from common import CLASSES, FEATURES, NumpyGraphModel


def diagnose(dataset, artifact):
    manifest = json.loads((dataset / "manifest.json").read_text())
    model = NumpyGraphModel(artifact)
    feature_values = defaultdict(list)
    confusion = defaultdict(Counter)
    for filename in manifest["files"]:
        payload = json.loads((dataset / filename).read_text())
        split, world = payload["split"], payload["group"][0]
        for graph in payload["graphs"]:
            x = np.asarray(graph["x"], dtype=float)
            feature_values[(split, world)].append(x)
            if split == "validation":
                key = ("temporal_x" if model.artifact["architecture"].startswith("temporal")
                       else "x")
                predicted = model.predict(graph[key], graph["adjacency"]).argmax(1)
                confusion[world].update((CLASSES[t], CLASSES[p])
                                        for t, p in zip(graph["labels"], predicted))
    distributions = {}
    for (split, world), values in feature_values.items():
        matrix = np.concatenate(values)
        distributions[f"{split}:{world}"] = {
            name: {"mean": float(matrix[:, index].mean()),
                   "std": float(matrix[:, index].std())}
            for index, name in enumerate(FEATURES)}
    train = np.concatenate([np.concatenate(value) for (split, _), value
                            in feature_values.items() if split == "train"])
    validation = np.concatenate([np.concatenate(value) for (split, _), value
                                 in feature_values.items() if split == "validation"])
    scale = np.maximum(train.std(0), 1e-6)
    shift = sorted(({"feature": name,
                     "standardized_mean_shift": float(abs(validation[:, index].mean() -
                                                          train[:, index].mean()) / scale[index])}
                    for index, name in enumerate(FEATURES)),
                   key=lambda item: item["standardized_mean_shift"], reverse=True)
    return {"schema_version": 1,
            "target_errors": {world: {
                "healthy_to_robot_fault": counts[("healthy", "robot_fault")],
                "occlusion_to_healthy": counts[("occluded_or_degraded", "healthy")],
                "confusion_matrix": {f"{a}->{b}": count for (a, b), count in counts.items()}}
                for world, counts in confusion.items()},
            "largest_feature_shifts": shift, "distributions": distributions}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = diagnose(args.dataset, args.artifact)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["target_errors"], indent=2))


if __name__ == "__main__":
    main()
