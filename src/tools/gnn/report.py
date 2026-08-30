#!/usr/bin/env python3
"""Generate an evidence-aware model comparison report and core figures."""

import argparse
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CLASSES


def matrix(metrics):
    result = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for key, count in metrics.get("confusion_matrix", {}).items():
        truth, predicted = key.split("->", 1)
        result[CLASSES.index(truth), CLASSES.index(predicted)] = count
    return result


def generate(report, output):
    output.mkdir(parents=True, exist_ok=True)
    models = list(report)
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), squeeze=False)
    for axis, name in zip(axes[0], models):
        values = matrix(report[name])
        normalized = values / np.maximum(values.sum(1, keepdims=True), 1)
        axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        for row in range(len(CLASSES)):
            for column in range(len(CLASSES)):
                axis.text(column, row, str(values[row, column]), ha="center", va="center")
        axis.set_title(name)
        axis.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
        axis.set_yticks(range(len(CLASSES)), CLASSES)
    fig.tight_layout(); fig.savefig(output / "confusion_matrices.png", dpi=180); plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4))
    for name, metrics in report.items():
        bins = metrics.get("reliability_bins") or []
        axis.plot([item["mean_confidence"] for item in bins if item["count"]],
                  [item["accuracy"] for item in bins if item["count"]], marker="o", label=name)
    axis.plot([0, 1], [0, 1], "k--", label="ideal")
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence", ylabel="Accuracy")
    axis.legend(); fig.tight_layout(); fig.savefig(output / "reliability.png", dpi=180); plt.close(fig)

    rows = []
    for name, metrics in report.items():
        recalls = [metrics["per_class"][label].get("recall") for label in CLASSES]
        rows.append((name, metrics.get("accuracy"), metrics.get("macro_f1"),
                     metrics.get("expected_calibration_error"), recalls))
    support_complete = all(all(value is not None for value in row[-1]) for row in rows)
    table = "".join("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td>%s</tr>" % (
        html.escape(name), accuracy, macro, "N/A" if ece is None else ece,
        "".join(f"<td>{'N/A' if value is None else f'{value:.3f}'}</td>" for value in recalls))
        for name, accuracy, macro, ece, recalls in rows)
    warning = "" if support_complete else (
        "<p class='warning'>Incomplete class support: aggregate accuracy is not five-class evidence.</p>")
    headers = "".join(f"<th>{html.escape(label)} recall</th>" for label in CLASSES)
    (output / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Model comparison</title>"
        "<style>body{font:15px system-ui;max-width:1200px;margin:auto;padding:2rem}"
        "table{border-collapse:collapse}th,td{padding:.45rem;border:1px solid #bbb}"
        ".warning{background:#ffe3b3;padding:1rem}</style><h1>Model comparison</h1>" + warning +
        f"<table><tr><th>Model</th><th>Accuracy</th><th>Macro-F1</th><th>ECE</th>{headers}</tr>{table}</table>"
        "<h2>Confusion matrices</h2><img src='confusion_matrices.png' style='max-width:100%'>"
        "<h2>Reliability</h2><img src='reliability.png' style='max-width:700px'>")
    return {"models": models, "complete_five_class_support": support_complete}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = generate(json.loads(args.comparison.read_text()), args.output)
    (args.output / "report_manifest.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
