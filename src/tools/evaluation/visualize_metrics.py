#!/usr/bin/env python3
"""Create an evidence-aware performance dashboard from evaluator JSON files."""

import argparse
import html
import json
import os
from pathlib import Path
import tempfile


HEADLINES = (
    ("Moved AP", "moved_average_precision", 1.0, "higher"),
    ("Moved recall", "moved_recall", 1.0, "higher"),
    ("Macro F1", "macro_f1", 1.0, "higher"),
    ("Event coverage", "event_coverage_rate", 1.0, "higher"),
    ("Repair success", "moved_repair_success_rate", 1.0, "higher"),
    ("Held-out reduction", "held_out_relative_reduction_mean", 0.10, "higher"),
    ("Local graph fraction", "localized_graph_fraction_mean", 0.25, "lower"),
    ("Runtime / oracle", "local_to_global_runtime_ratio_mean", 0.50, "lower"),
    ("ATE RMSE (m)", "ate_rmse", None, "lower"),
    ("Calibration error", "expected_calibration_error", None, "lower"),
)


def load_metrics(paths):
    loaded = []
    for path in paths:
        data = json.loads(path.read_text())
        loaded.append((path.stem, data))
    return loaded


def first_value(loaded, key):
    for source, metrics in loaded:
        value = metrics.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return source, float(value)
    return None, None


def confusion_data(metrics):
    raw = metrics.get("confusion_matrix", {})
    pairs = []
    for key, value in raw.items():
        if "->" in key:
            truth, prediction = key.split("->", 1)
            pairs.append((truth, prediction, float(value)))
    labels = sorted({label for pair in pairs for label in pair[:2]})
    matrix = [[0.0 for _ in labels] for _ in labels]
    for truth, prediction, value in pairs:
        matrix[labels.index(truth)][labels.index(prediction)] = value
    return labels, matrix


def make_figure(loaded, output):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "localization-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figure, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    available = []
    missing = []
    for label, key, gate, direction in HEADLINES:
        source, value = first_value(loaded, key)
        if value is None:
            missing.append(label)
        else:
            available.append((label, value, gate, direction, source))
    axis = axes[0, 0]
    labels = [item[0] for item in available]
    display = []
    colors = []
    for _, value, gate, direction, _ in available:
        if gate is None:
            display.append(value)
            colors.append("#457b9d")
        else:
            display.append(value / gate if direction == "higher" else gate / value if value else 1.5)
            passed = value >= gate if direction == "higher" else value <= gate
            colors.append("#2a9d8f" if passed else "#e76f51")
    if available:
        positions = np.arange(len(available))
        axis.barh(positions, display, color=colors)
        axis.set_yticks(positions, labels)
        axis.invert_yaxis()
        axis.axvline(1.0, color="black", linestyle="--", linewidth=1, label="gate")
        for position, item in enumerate(available):
            axis.text(display[position], position, f" {item[1]:.3g}", va="center")
        axis.set_xlabel("gate-normalized value (ungated metrics shown raw)")
    else:
        axis.text(.5, .5, "No headline metrics available", ha="center")
    axis.set_title("Headline performance and preregistered gates")

    diagnosis = max(loaded, key=lambda item: len(item[1].get("confusion_matrix", {})))[1]
    class_labels, matrix = confusion_data(diagnosis)
    axis = axes[0, 1]
    if class_labels:
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_xticks(range(len(class_labels)), class_labels, rotation=35, ha="right")
        axis.set_yticks(range(len(class_labels)), class_labels)
        axis.set_xlabel("predicted")
        axis.set_ylabel("true")
        for row in range(len(class_labels)):
            for column in range(len(class_labels)):
                axis.text(column, row, f"{matrix[row][column]:g}", ha="center", va="center")
        figure.colorbar(image, ax=axis, fraction=.046)
    else:
        axis.text(.5, .5, "Confusion matrix N/A", ha="center")
    axis.set_title("Diagnosis confusion matrix")

    axis = axes[1, 0]
    bins = diagnosis.get("reliability_bins", [])
    valid = [item for item in bins if item.get("count", 0) and item.get("accuracy") is not None]
    if valid:
        confidence = [item["mean_confidence"] for item in valid]
        accuracy = [item["accuracy"] for item in valid]
        size = [max(25, item["count"] * 8) for item in valid]
        axis.scatter(confidence, accuracy, s=size, color="#457b9d", alpha=.8)
        axis.plot([0, 1], [0, 1], "--", color="black")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xlabel("mean confidence")
        axis.set_ylabel("empirical accuracy")
    else:
        axis.text(.5, .5, "Calibration evidence N/A", ha="center")
    axis.set_title("Reliability diagram (marker size = bin count)")

    axis = axes[1, 1]
    ablations = diagnosis.get("ablations", {})
    names, ap_values, f1_values = [], [], []
    for name, values in sorted(ablations.items()):
        ap = values.get("moved_average_precision")
        f1 = values.get("macro_f1")
        if ap is not None or f1 is not None:
            names.append(name)
            ap_values.append(float(ap) if ap is not None else np.nan)
            f1_values.append(float(f1) if f1 is not None else np.nan)
    if names:
        positions = np.arange(len(names))
        axis.bar(positions - .18, ap_values, .36, label="Moved AP")
        axis.bar(positions + .18, f1_values, .36, label="Macro F1")
        axis.set_xticks(positions, names, rotation=30, ha="right")
        axis.set_ylim(0, 1.05)
        axis.legend()
    else:
        axis.text(.5, .5, "Comparator evidence N/A", ha="center")
    axis.set_title("Diagnosis ablations")

    figure.suptitle("Graph-aware landmark diagnosis and repair dashboard", fontsize=16)
    figure.savefig(output, dpi=170)
    plt.close(figure)
    return available, missing


def make_html(loaded, image_name, available, missing, output):
    rows = []
    for label, value, gate, direction, source in available:
        if gate is None:
            outcome = "descriptive"
        else:
            passed = value >= gate if direction == "higher" else value <= gate
            outcome = "PASS" if passed else "FAIL"
        gate_text = "N/A" if gate is None else f"{gate:g}"
        rows.append(f"<tr><td>{html.escape(label)}</td><td>{value:.6g}</td>"
                    f"<td>{gate_text}</td><td>{outcome}</td>"
                    f"<td>{html.escape(source)}</td></tr>")
    missing_html = ", ".join(html.escape(item) for item in missing) or "None"
    document = """<!doctype html><meta charset=\"utf-8\"><title>Performance dashboard</title>
<style>body{font:16px system-ui;max-width:1200px;margin:2rem auto;padding:0 1rem;color:#17202a}
img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%}th,td{padding:.5rem;border-bottom:1px solid #ddd;text-align:left}
.note{background:#fff3cd;padding:1rem;border-radius:.4rem}</style>
<h1>Algorithm performance dashboard</h1>
<p class=\"note\"><strong>Missing evidence stays N/A.</strong> This report does not convert absent measurements to zero. Missing: __MISSING__.</p>
<img src=\"__IMAGE__\" alt=\"Performance charts\">
<h2>Metric audit</h2><table><thead><tr><th>Metric</th><th>Value</th><th>Gate</th><th>Outcome</th><th>Source</th></tr></thead><tbody>__ROWS__</tbody></table>
"""
    output.write_text(document.replace("__MISSING__", missing_html)
                      .replace("__IMAGE__", html.escape(image_name))
                      .replace("__ROWS__", "".join(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path, help="evaluator metric JSON files")
    parser.add_argument("--output-dir", type=Path, default=Path("metrics_dashboard"))
    arguments = parser.parse_args()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    loaded = load_metrics(arguments.metrics)
    image = arguments.output_dir / "dashboard.png"
    available, missing = make_figure(loaded, image)
    report = arguments.output_dir / "index.html"
    make_html(loaded, image.name, available, missing, report)
    print(report)


if __name__ == "__main__":
    main()
