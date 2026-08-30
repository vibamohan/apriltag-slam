#!/usr/bin/env python3
"""Create publication-style learned-health confusion and SHAP figures."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CLASSES, FEATURES

DISPLAY = {
    "healthy": "Healthy", "moved": "Moved", "robot_fault": "Robot fault",
    "missing": "Missing", "occluded_or_degraded": "Occluded/degraded"}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save(fig, output, name):
    fig.tight_layout()
    fig.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def confusion_matrix(metrics):
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for key, value in metrics["confusion_matrix"].items():
        truth, prediction = key.split("->")
        matrix[CLASSES.index(truth), CLASSES.index(prediction)] = value
    return matrix


def confusion_figure(report, output):
    selected = [("bayesian", "Bayesian baseline"),
                ("missing4", "Tuned temporal GraphSAGE")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, (key, title) in zip(axes, selected):
        matrix = confusion_matrix(report[key])
        normalized = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
        image = axis.imshow(normalized, cmap="Blues", vmin=0., vmax=1.)
        for row in range(len(CLASSES)):
            for column in range(len(CLASSES)):
                axis.text(column, row, f"{matrix[row, column]}\n{normalized[row, column]:.0%}",
                          ha="center", va="center",
                          color="white" if normalized[row, column] > .55 else "black",
                          fontsize=8)
        axis.set_title(f"{title}\nmacro-F1={report[key]['macro_f1']:.3f}")
        axis.set_xticks(range(len(CLASSES)), [DISPLAY[name] for name in CLASSES],
                        rotation=35, ha="right")
        axis.set_yticks(range(len(CLASSES)), [DISPLAY[name] for name in CLASSES])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Ground truth")
    fig.colorbar(image, ax=axes, label="Row-normalized rate", shrink=.8)
    fig.savefig(output / "confusion_matrices.png", dpi=220, bbox_inches="tight")
    fig.savefig(output / "confusion_matrices.pdf", bbox_inches="tight")
    plt.close(fig)


def global_shap_figure(records, output):
    values = defaultdict(list)
    for record in records:
        for name, value in record["feature_attributions"].items():
            values[name].append(abs(float(value)))
    ranked = sorted(((float(np.mean(items)), name) for name, items in values.items()),
                    reverse=True)
    scores, names = zip(*ranked)
    fig, axis = plt.subplots(figsize=(8, 6))
    positions = np.arange(len(names))
    axis.barh(positions, scores, color="#3268a8")
    axis.set_yticks(positions, [name.replace("_", " ") for name in names], fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("Mean |SHAP value|")
    axis.set_title(f"Global GNN feature importance ({len(records)} landmark decisions)")
    save(fig, output, "shap_global_feature_importance")


def local_shap_figure(record, output):
    ranked = sorted(((float(value), name) for name, value in
                     record["feature_attributions"].items()), key=lambda item: abs(item[0]),
                    reverse=True)[:10]
    values, names = zip(*ranked)
    colors = ["#c43b3b" if value > 0 else "#3575b5" for value in values]
    fig, axis = plt.subplots(figsize=(8, 5))
    positions = np.arange(len(names))
    axis.barh(positions, values, color=colors)
    axis.axvline(0., color="black", linewidth=.8)
    axis.set_yticks(positions, [name.replace("_", " ") for name in names], fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel(f"SHAP contribution to P({record['predicted_class']})")
    axis.set_title(
        f"Landmark {record['landmark_id']} at snapshot {record['snapshot_id']}\n"
        f"truth={record['truth_class']}, predicted={record['predicted_class']}, "
        f"confidence={record['confidence']:.3f}")
    save(fig, output, "shap_local_landmark")


def influence_graph(record, output):
    neighbors = record.get("neighbor_attributions", [])[:8]
    fig, axis = plt.subplots(figsize=(7, 6))
    axis.set_aspect("equal")
    axis.axis("off")
    center = np.asarray([0., 0.])
    axis.scatter(*center, s=1600, color="#f29f3d", edgecolor="black", zorder=3)
    axis.text(*center, f"Target\nL{record['landmark_id']}\n"
              f"{record['predicted_class']}\n{record['confidence']:.2f}",
              ha="center", va="center", fontsize=9, zorder=4)
    if not neighbors:
        axis.text(0., -.55, "No co-visible neighbor influence recorded", ha="center")
    for index, item in enumerate(neighbors):
        angle = 2 * np.pi * index / max(1, len(neighbors))
        point = np.asarray([np.cos(angle), np.sin(angle)])
        attribution = float(item["attribution"])
        color = "#c43b3b" if attribution > 0 else "#3575b5"
        width = 1.5 + 8 * min(1., abs(attribution))
        axis.plot([center[0], point[0]], [center[1], point[1]],
                  color=color, linewidth=width, alpha=.8, zorder=1)
        axis.scatter(*point, s=700, color="#d9e7f5", edgecolor="black", zorder=2)
        axis.text(*point, f"L{item['landmark_id']}\n{attribution:+.3f}",
                  ha="center", va="center", fontsize=8, zorder=3)
    axis.set_xlim(-1.4, 1.4)
    axis.set_ylim(-1.3, 1.3)
    axis.set_title("Integrated-gradient landmark influence on target diagnosis")
    save(fig, output, "shap_landmark_influence_graph")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("comparison", type=Path)
    parser.add_argument("explanations", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = json.loads(args.comparison.read_text())
    records = [record for path in args.explanations for record in read_jsonl(path)]
    if not records:
        raise ValueError("at least one SHAP explanation is required")
    confusion_figure(report, args.output)
    global_shap_figure(records, args.output)
    # Prefer a drift-related decision whose graph explanation has real topology.
    selected = next((record for record in records
                     if record["truth_class"] in ("moved", "robot_fault")
                     and record.get("neighbor_attributions")), None)
    if selected is None:
        selected = next((record for record in records
                         if record["truth_class"] in ("moved", "robot_fault")), records[0])
    local_shap_figure(selected, args.output)
    influence_graph(selected, args.output)
    manifest = {
        "schema_version": 1, "explanation_count": len(records),
        "selected_snapshot_id": selected["snapshot_id"],
        "selected_landmark_id": selected["landmark_id"],
        "selected_truth": selected["truth_class"],
        "selected_prediction": selected["predicted_class"],
        "figures": sorted(path.name for path in args.output.glob("*.png"))}
    (args.output / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
