#!/usr/bin/env python3
"""Create a conservative, reproducible Bayesian-versus-GNN selection report."""

import argparse
import json
from pathlib import Path


GNN_GATES = {
    "minimum_accuracy": 0.80,
    "minimum_macro_f1": 0.50,
    "minimum_safety_class_recall": 0.50,
    "maximum_healthy_recall_regression": 0.02,
    "maximum_ece": 0.10,
    "maximum_p95_inference_ms": 100.0,
    "minimum_macro_f1_advantage": 0.02,
}
SAFETY_CLASSES = ("moved", "robot_fault", "missing", "occluded_or_degraded")


def select(report, gnn_name):
    bayesian, gnn = report["bayesian"], report[gnn_name]
    recalls = {name: gnn["per_class"][name]["recall"] for name in SAFETY_CLASSES}
    checks = {
        "accuracy": gnn["accuracy"] >= GNN_GATES["minimum_accuracy"],
        "macro_f1": gnn["macro_f1"] >= GNN_GATES["minimum_macro_f1"],
        "all_safety_class_recall": all(
            value is not None and value >= GNN_GATES["minimum_safety_class_recall"]
            for value in recalls.values()),
        "healthy_recall_noninferiority": (
            gnn["per_class"]["healthy"]["recall"] >=
            bayesian["per_class"]["healthy"]["recall"] -
            GNN_GATES["maximum_healthy_recall_regression"]),
        "calibration": (gnn.get("expected_calibration_error") is not None and
                        gnn["expected_calibration_error"] <= GNN_GATES["maximum_ece"]),
        "runtime": (gnn.get("inference_ms", {}).get("p95") is not None and
                    gnn["inference_ms"]["p95"] <=
                    GNN_GATES["maximum_p95_inference_ms"]),
        "macro_f1_advantage": (
            gnn["macro_f1"] >= bayesian["macro_f1"] +
            GNN_GATES["minimum_macro_f1_advantage"]),
    }
    deploy_gnn = all(checks.values())
    return {
        "selected_authoritative_model": gnn_name if deploy_gnn else "bayesian",
        "gnn_role": "authoritative" if deploy_gnn else "shadow_only",
        "selection_checks": checks,
        "failed_checks": [name for name, passed in checks.items() if not passed],
        "metrics": {name: {
            "accuracy": value.get("accuracy"), "macro_f1": value.get("macro_f1"),
            "healthy_recall": value["per_class"]["healthy"]["recall"],
            "moved_f1": value["per_class"]["moved"]["f1"],
            "robot_fault_f1": value["per_class"]["robot_fault"]["f1"],
            "missing_f1": value["per_class"]["missing"]["f1"],
            "occluded_f1": value["per_class"]["occluded_or_degraded"]["f1"],
            "ece": value.get("expected_calibration_error"),
            "p95_inference_ms": value.get("inference_ms", {}).get("p95"),
        } for name, value in (("bayesian", bayesian), (gnn_name, gnn))},
        "interpretation": (
            "The Bayesian detector remains authoritative. The GNN is a shadow-mode "
            "moved-landmark specialist until every held-out safety gate passes."
            if not deploy_gnn else
            "The GNN passed every preregistered superiority and safety gate."
        ),
        "limitation": (
            "Model selection does not establish publication readiness; multi-seed "
            "confidence intervals and repair-level safety remain separate gates."
        ),
    }


def markdown(result):
    names = list(result["metrics"])
    rows = ["| Metric | " + " | ".join(names) + " |",
            "|---|" + "---:|" * len(names)]
    for key in ("accuracy", "macro_f1", "healthy_recall", "moved_f1",
                "robot_fault_f1", "missing_f1", "occluded_f1", "ece",
                "p95_inference_ms"):
        values = [result["metrics"][name][key] for name in names]
        rows.append(f"| {key} | " + " | ".join(
            "N/A" if value is None else f"{value:.4f}" for value in values) + " |")
    failed = ", ".join(result["failed_checks"]) or "none"
    return ("# Frozen held-out model comparison\n\n" + "\n".join(rows) +
            f"\n\n**Recommendation:** `{result['selected_authoritative_model']}`. " +
            result["interpretation"] + f"\n\nFailed GNN gates: {failed}.\n\n" +
            result["limitation"] + "\n")


def plot(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    models = list(result["metrics"])
    metrics = ("accuracy", "macro_f1", "healthy_recall", "moved_f1",
               "robot_fault_f1", "missing_f1", "occluded_f1")
    positions = np.arange(len(metrics))
    width = .36
    figure, axis = plt.subplots(figsize=(11, 5.5))
    for index, model in enumerate(models):
        values = [result["metrics"][model][metric] or 0.0 for metric in metrics]
        axis.bar(positions + (index - .5) * width, values, width, label=model)
    axis.axhline(.5, color="black", linestyle="--", linewidth=.8,
                 label="minimum class-performance reference")
    axis.set_xticks(positions, [name.replace("_", "\n") for name in metrics])
    axis.set_ylim(0., 1.)
    axis.set_ylabel("Score")
    axis.set_title("Frozen held-out Bayesian versus temporal-GNN comparison")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "model_comparison.png", dpi=220)
    figure.savefig(output / "model_comparison.pdf")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--gnn", default="temporal_graphsage_calibrated")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = json.loads(args.comparison.read_text())
    result = select(report, args.gnn)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "model_selection.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n")
    (args.output / "model_selection.md").write_text(markdown(result))
    plot(result, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
