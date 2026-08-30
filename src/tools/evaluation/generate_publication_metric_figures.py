#!/usr/bin/env python3
"""Generate paper-ready figures for the mentor-demo metric comparison."""

import argparse
import csv
import os
import re
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "localization-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


BLUE = "#2166ac"
ORANGE = "#d6604d"
GREEN = "#1b7837"
GRAY = "#8c96a0"
LIGHT = "#eef3f6"
DARK = "#263238"


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
    })


def summary_values(path):
    text = path.read_text()
    patterns = {
        "ate": r"ATE:\s+([0-9.]+)",
        "rpe_t": r"Translation RPE RMSE:\s+([0-9.]+)",
        "rpe_r": r"Rotation RPE RMSE:\s+([0-9.]+)",
        "landmark": r"LANDMARK ESTIMATION.*?Position RMSE:\s+([0-9.]+)",
        "landmark_p95": r"LANDMARK ESTIMATION.*?95th percentile:\s+([0-9.]+)",
        "f1": r"LANDMARK HEALTH.*?F1:\s+([0-9.]+)",
        "false_degradation": r"False degradation rate:\s+([0-9.]+)",
        "detection_latency": r"FAILURE DETECTION.*?Mean latency:\s+([0-9.]+)",
        "repair_success": r"Repair success rate:\s+([0-9.]+)",
        "repair_latency": r"Median repair latency:\s+([0-9.]+)",
    }
    values = {}
    for name, pattern in patterns.items():
        match = re.search(pattern, text, re.DOTALL)
        if not match:
            raise ValueError(f"missing {name} in {path}")
        values[name] = float(match.group(1))
    return values


def save(figure, output, stem):
    for extension in ("pdf", "svg", "png"):
        figure.savefig(output / f"{stem}.{extension}", dpi=300)
    plt.close(figure)


def suite_comparison(previous, current, output):
    metrics = (
        ("Whole-trajectory ATE", "ate", "m", False),
        ("Translation RPE", "rpe_t", "m", False),
        ("Rotation RPE", "rpe_r", "rad", False),
        ("Landmark RMSE", "landmark", "m", False),
        ("Landmark p95", "landmark_p95", "m", False),
        ("Diagnosis F1", "f1", "", True),
        ("False degradation", "false_degradation", "", False),
        ("Detection latency", "detection_latency", "s", False),
        ("Repair success", "repair_success", "", True),
        ("Repair latency", "repair_latency", "s", False),
    )
    figure, axes = plt.subplots(1, 2, figsize=(7.3, 4.5),
                               gridspec_kw={"width_ratios": [1.55, 1], "wspace": .38})
    axis = axes[0]
    y = np.arange(len(metrics))[::-1]
    for position, (label, key, unit, higher) in zip(y, metrics):
        old, new = previous[key], current[key]
        ratio = new / old
        improved = new > old if higher else new < old
        color = GREEN if improved else ORANGE
        axis.plot([1, ratio], [position, position], color="#c5cdd3", linewidth=2, zorder=1)
        axis.scatter(1, position, color=GRAY, s=28, zorder=2)
        axis.scatter(ratio, position, color=color, s=35, zorder=3)
        direction = 100 * ((new - old) / old)
        axis.text(max(1, ratio) + .025, position,
                  f"{direction:+.1f}%", va="center", color=color, fontsize=8, fontweight="bold")
    axis.axvline(1, color="#607d8b", linewidth=.8, linestyle="--")
    axis.set_yticks(y, [item[0] for item in metrics])
    axis.set_xlabel("Current / previous metric value")
    axis.set_title("a  Relative change", loc="left")
    axis.grid(axis="x", alpha=.18)
    axis.set_xlim(0.58, 1.55)
    handles = [Line2D([], [], marker="o", linestyle="", color=color, label=label, markersize=5)
               for color, label in ((GRAY, "previous"), (GREEN, "improvement"), (ORANGE, "regression"))]
    axis.legend(handles=handles, frameon=False, fontsize=7.5, ncol=3, loc="upper left",
                bbox_to_anchor=(0, -.12), borderaxespad=0, handletextpad=.25, columnspacing=.8)

    axis = axes[1]
    key_metrics = metrics[:5]
    positions = np.arange(len(key_metrics))
    width = .36
    old = [previous[item[1]] for item in key_metrics]
    new = [current[item[1]] for item in key_metrics]
    axis.bar(positions - width / 2, old, width, color=GRAY, label="Previous")
    axis.bar(positions + width / 2, new, width, color=BLUE, label="Current")
    axis.set_xticks(positions, ["ATE", "RPE-t", "RPE-r", "LM\nRMSE", "LM\np95"], fontsize=8)
    axis.set_ylabel("Error magnitude")
    axis.set_title("b  Absolute errors", loc="left")
    axis.legend(frameon=False, fontsize=8)
    axis.grid(axis="y", alpha=.18)
    figure.suptitle("Aggregate accuracy improved, while diagnosis metrics were mixed", y=1.01, fontsize=11, fontweight="bold")
    save(figure, output, "fig1_suite_metric_comparison")


def repair_comparison(csv_path, output):
    rows = list(csv.DictReader(csv_path.open()))
    rows = [row for row in rows if row["held_out_improvement"]]
    short = ["Cluttered\ndisplacement", "Static\ndisplacement", "Noisy camera\nrotation", "Open-room\ntranslation"]
    held = [float(row["held_out_improvement"]) for row in rows]
    robot = [float(row["robot_improvement"]) for row in rows]
    landmark = [float(row["landmark_improvement"]) for row in rows]
    speedup = [float(row["repair_speedup"]) for row in rows]

    figure, axes = plt.subplots(1, 2, figsize=(7.1, 3.45), gridspec_kw={"width_ratios": [1.7, 1]})
    axis = axes[0]
    x = np.arange(len(rows))
    width = .24
    axis.bar(x - width, held, width, color=BLUE, label="Held-out reprojection")
    axis.bar(x, robot, width, color=GREEN, label="Robot recovery")
    axis.bar(x + width, landmark, width, color="#b7832f", label="Landmark error")
    axis.axhline(0, color=DARK, linewidth=.8)
    axis.set_xticks(x, short, fontsize=7.5)
    axis.set_ylabel("Error reduction (%)")
    axis.set_title("a  Benefit of each committed repair", loc="left")
    axis.legend(frameon=False, fontsize=7.5, ncol=1)
    axis.grid(axis="y", alpha=.18)

    axis = axes[1]
    colors = [GREEN if value >= 1 else ORANGE for value in speedup]
    axis.barh(np.arange(len(rows))[::-1], speedup, color=colors)
    axis.axvline(1, color=DARK, linestyle="--", linewidth=.8)
    axis.set_yticks(np.arange(len(rows))[::-1], short, fontsize=7.5)
    axis.set_xlabel("Global / local runtime (×)")
    axis.set_title("b  Local repair speedup", loc="left")
    axis.grid(axis="x", alpha=.18)
    for position, value in zip(np.arange(len(rows))[::-1], speedup):
        axis.text(value + .2, position, f"{value:.1f}×", va="center", fontsize=8)
    figure.suptitle("Repair usually generalized beyond fitted observations", y=1.02, fontsize=11, fontweight="bold")
    save(figure, output, "fig2_repair_benefit_and_efficiency")


def capability_matrix(output):
    studies = ["This work", "TagSLAM", "Moving-LM\nSLAM", "Switchable\nconstraints",
               "DCS", "GNC", "DynaSLAM", "DYNEMO-\nSLAM", "iSAM2"]
    capabilities = ["Causal fault\ndiagnosis", "Persistent-LM\nreplacement", "Held-out repair\ngate",
                    "Rollback", "Bounded/local\nupdate", "Outlier/dynamic\nrobustness",
                    "Whole-trajectory\naccuracy", "Real-world\nevaluation"]
    # 0 = absent/not a target, 1 = partial/indirect, 2 = explicit evaluation.
    values = np.array([
        [2, 2, 2, 2, 2, 2, 2, 0],
        [0, 0, 0, 0, 1, 1, 2, 2],
        [1, 0, 0, 0, 1, 2, 2, 1],
        [0, 0, 0, 0, 0, 2, 2, 1],
        [0, 0, 0, 0, 0, 2, 2, 1],
        [0, 0, 0, 0, 0, 2, 2, 1],
        [0, 0, 0, 0, 1, 2, 2, 2],
        [1, 0, 0, 0, 1, 2, 2, 2],
        [0, 0, 0, 0, 2, 0, 2, 2],
    ])
    figure, axis = plt.subplots(figsize=(7.1, 4.25))
    cmap = ListedColormap(["#f2f3f4", "#a9c9df", BLUE])
    axis.imshow(values, cmap=cmap, vmin=0, vmax=2, aspect="auto")
    axis.set_xticks(np.arange(len(capabilities)), capabilities, fontsize=7.2,
                    rotation=34, ha="left", rotation_mode="anchor")
    axis.set_yticks(np.arange(len(studies)), studies, fontsize=8)
    axis.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False, length=0)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            symbol = ("—", "◐", "●")[values[row, column]]
            color = "white" if values[row, column] == 2 else DARK
            axis.text(column, row, symbol, ha="center", va="center", color=color, fontsize=11)
    axis.set_xticks(np.arange(-.5, len(capabilities), 1), minor=True)
    axis.set_yticks(np.arange(-.5, len(studies), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=1.5)
    axis.tick_params(which="minor", bottom=False, left=False)
    axis.set_title("Capability coverage in the closest research families", pad=68, fontsize=11)
    figure.text(.5, .01, "● explicit target/evaluation    ◐ partial or indirect coverage    — absent/not targeted",
                ha="center", fontsize=8, color=DARK)
    save(figure, output, "fig3_literature_capability_matrix")


def evaluation_diagram(output):
    figure, axis = plt.subplots(figsize=(7.1, 2.8))
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 4)
    axis.axis("off")
    boxes = (
        (0.1, 2.2, 1.65, 1.0, "Observations", "reprojection,\nvisibility,\nodometry", "#e7f0f8"),
        (2.1, 2.2, 1.65, 1.0, "Diagnosis", "health posterior\nand latency", "#e7f0f8"),
        (4.1, 2.2, 1.65, 1.0, "Proposal", "replacement\npose and local\nsubgraph", "#fff1d6"),
        (6.1, 2.2, 1.65, 1.0, "Safety gate", "held-out error\nand\nobservability", "#fff1d6"),
        (8.1, 2.2, 1.65, 1.0, "Transaction", "commit or\nrollback", "#e5f3e8"),
    )
    for x, y, width, height, title, detail, color in boxes:
        patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=.04,rounding_size=.08",
                               facecolor=color, edgecolor="#607d8b", linewidth=.9)
        axis.add_patch(patch)
        axis.text(x + width / 2, y + .68, title, ha="center", va="center", fontweight="bold")
        axis.text(x + width / 2, y + .29, detail, ha="center", va="center", fontsize=7.0, color="#455a64")
    for x in (1.75, 3.75, 5.75, 7.75):
        axis.add_patch(FancyArrowPatch((x + .03, 2.7), (x + .32, 2.7), arrowstyle="-|>",
                                       mutation_scale=10, color="#607d8b", linewidth=1))
    metrics = ((.2, .55, "Trajectory", "ATE, RPE, p95"),
               (2.15, .55, "Diagnosis", "F1, AP,\nfalse alarms"),
               (4.1, .55, "Repair benefit", "held-out and\nrecovery Δ"),
               (6.05, .55, "Efficiency", "runtime and\ngraph fraction"),
               (8.0, .55, "Resilience", "recovery time,\nNEES/NIS"))
    for x, y, title, detail in metrics:
        axis.add_patch(FancyBboxPatch((x, y), 1.75, .75, boxstyle="round,pad=.03",
                                      facecolor=LIGHT, edgecolor="none"))
        axis.text(x + .875, y + .48, title, ha="center", fontweight="bold", fontsize=8)
        axis.text(x + .875, y + .18, detail, ha="center", va="center", fontsize=6.6, color="#455a64")
    axis.text(.1, 3.62, "Map-repair evaluation: mechanism and evidence", fontsize=11, fontweight="bold")
    axis.text(.1, 1.55, "Metric families", fontsize=8, fontweight="bold", color="#455a64")
    save(figure, output, "fig4_map_repair_evaluation_diagram")


def write_captions(output):
    (output / "captions.md").write_text("""# Publication figure captions

## Figure 1 — Aggregate suite comparison

Comparison of the previous and current eleven-scenario Gazebo suites. Panel (a)
normalizes each current metric by its previous value; green denotes movement in
the favorable direction and red denotes regression. Panel (b) shows absolute
aggregate localization and landmark errors. Aggregate RMSE is sample-weighted
and must not be interpreted as the arithmetic mean of scenario changes.

## Figure 2 — Repair benefit and efficiency

Measured error reduction and computational speedup for the four scenarios with
committed repairs. Positive percentages indicate reduced error. Held-out
reprojection observations were excluded from repair optimization. Global/local
runtime ratios above one indicate that localized repair was faster. These are
four single-seed case studies, not confidence intervals.

## Figure 3 — Literature capability matrix

Qualitative comparison with the closest research families. A filled circle
denotes an explicit method target or evaluation, a half-filled circle denotes
partial or indirect coverage, and a dash denotes a capability that is absent or
not targeted. The matrix compares capability coverage, not numerical ranking.
Assignments are based on the primary sources listed in
`notes/mentor-demo-metrics-literature-comparison-2026-08-16.md`.

## Figure 4 — Evaluation design

Map-repair mechanism and corresponding evidence layers. Observations drive
causal diagnosis and replacement-pose proposal; observability and held-out
accuracy gate an atomic commit or rollback. The lower row distinguishes
trajectory accuracy, diagnosis, repair benefit, efficiency, and resilience.
Recovery time and NEES/NIS are proposed additions rather than current results.
""")


def generate(current_root, previous_root, output):
    configure_style()
    output.mkdir(parents=True, exist_ok=True)
    current = summary_values(current_root / "summary.txt")
    previous = summary_values(previous_root / "summary.txt")
    suite_comparison(previous, current, output)
    repair_comparison(current_root / "metric_research" / "index.csv", output)
    capability_matrix(output)
    evaluation_diagram(output)
    write_captions(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(generate(args.current.resolve(), args.previous.resolve(), args.output.resolve()))


if __name__ == "__main__":
    main()
