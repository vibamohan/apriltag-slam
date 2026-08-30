#!/usr/bin/env python3
"""Generate model-agnostic feature and neighbor attribution audit records."""

import argparse
import json
from pathlib import Path

import numpy as np

from common import CLASSES, FEATURES, NumpyGraphModel
from evaluate import graphs


def explain_graph(model, graph, shap_samples=64):
    import shap
    key = ("temporal_x" if model.artifact["architecture"].startswith("temporal_graphsage")
           else "x")
    x = np.asarray(graph[key], dtype=np.float32)
    adjacency = np.asarray(graph["adjacency"], dtype=np.float32)
    baseline = model.predict(x, adjacency)
    records = []
    history = x.shape[1] // len(FEATURES)
    for node, landmark_id in enumerate(graph["landmark_ids"]):
        predicted = int(baseline[node].argmax())
        def predict_node(batch):
            output = []
            for candidate in np.asarray(batch, dtype=np.float32):
                changed = x.copy()
                changed[node] = candidate
                output.append(model.predict(changed, adjacency)[node])
            return np.asarray(output)

        background = np.tile(model.mean, history)[None, :]
        values = shap.KernelExplainer(predict_node, background).shap_values(
            x[node:node + 1], nsamples=shap_samples, silent=True)
        if isinstance(values, list):
            selected = np.asarray(values[predicted])[0]
        else:
            array = np.asarray(values)
            selected = array[0, :, predicted] if array.ndim == 3 else array[0]
        feature_effect = np.asarray(selected).reshape(history, len(FEATURES)).sum(0).tolist()
        neighbors = []
        for other, other_id in enumerate(graph["landmark_ids"]):
            if other == node or not adjacency[node, other]:
                continue
            # Numerical integrated gradients from an absent edge (0) to the
            # observed edge (1). This preserves the model-agnostic exported
            # NumPy contract while attributing graph connectivity itself.
            derivatives = []
            epsilon = 1e-3
            for alpha in np.linspace(epsilon, 1. - epsilon, 16):
                low, high = adjacency.copy(), adjacency.copy()
                low[node, other] = low[other, node] = alpha - epsilon
                high[node, other] = high[other, node] = alpha + epsilon
                derivatives.append((model.predict(x, high)[node, predicted] -
                                    model.predict(x, low)[node, predicted]) / (2 * epsilon))
            effect = float(np.mean(derivatives))
            neighbors.append({"landmark_id": other_id, "attribution": effect})
        records.append({"snapshot_id": graph["snapshot_id"], "landmark_id": landmark_id,
                        "truth_class": CLASSES[int(graph["labels"][node])],
                        "predicted_class": CLASSES[predicted],
                        "class_probabilities": dict(zip(CLASSES, baseline[node].tolist())),
                        "confidence": float(baseline[node, predicted]),
                        "feature_values": dict(zip(
                            FEATURES, x[node, -len(FEATURES):].tolist())),
                        "feature_attribution_method": "SHAP KernelExplainer",
                        "feature_attributions": dict(zip(FEATURES, feature_effect)),
                        "neighbor_attribution_method": "numerical integrated gradients",
                        "neighbor_attributions": sorted(
                            neighbors, key=lambda row: abs(row["attribution"]), reverse=True)})
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--truth", choices=CLASSES,
                        help="explain only graphs containing this ground-truth class")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--shap-samples", type=int, default=64)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    model = NumpyGraphModel(args.model)
    selected_graphs = graphs(args.dataset, args.split)
    if args.truth:
        label = CLASSES.index(args.truth)
        selected_graphs = [graph for graph in selected_graphs if label in graph["labels"]]
    records = [record for graph in selected_graphs[:args.limit]
               for record in explain_graph(model, graph, args.shap_samples)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(row, sort_keys=True) for row in records) + "\n")


if __name__ == "__main__":
    main()
