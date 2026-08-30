#!/usr/bin/env python3
"""Verify exported NumPy inference against the authoritative PyTorch checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import FEATURES, NumpyGraphModel
from evaluate import graphs
from train import HealthModel


def verify(dataset, model_directory, tolerance=1e-5):
    exported = NumpyGraphModel(model_directory / "model.json")
    checkpoint = torch.load(
        model_directory / "checkpoint.pt", map_location="cpu", weights_only=True)
    architecture = exported.artifact["architecture"]
    input_size = len(FEATURES) * (exported.artifact["history_size"]
                                  if architecture.startswith("temporal_graphsage") else 1)
    model = HealthModel(architecture, input_size, exported.artifact["hidden_size"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    maximum = 0.
    for graph in graphs(dataset, "validation")[:100]:
        key = "temporal_x" if architecture.startswith("temporal_graphsage") else "x"
        raw = np.asarray(graph[key], dtype=np.float32)
        repeat = raw.shape[1] // len(FEATURES)
        normalized = (raw - np.tile(exported.mean, repeat)) / np.tile(exported.scale, repeat)
        adjacency = np.asarray(graph["adjacency"], dtype=np.float32)
        with torch.no_grad():
            torch_logits = model(torch.from_numpy(normalized),
                                 torch.from_numpy(adjacency)).numpy()
        # Calibration is applied after the parity-tested exported network.
        numpy_logits = exported.logits(raw, adjacency) - exported.decision_bias
        maximum = max(maximum, float(np.max(np.abs(torch_logits - numpy_logits))))
    result = {"maximum_absolute_logit_error": maximum, "tolerance": tolerance,
              "passed": maximum <= tolerance}
    if not result["passed"]:
        raise AssertionError(json.dumps(result))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("model_directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {path.name: verify(args.dataset, path) for path in args.model_directories}
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded)


if __name__ == "__main__":
    main()
