#!/usr/bin/env python3
"""Build an error-metric visualizer for executed experiment examples."""

import argparse
import csv
import html
import json
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "localization-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def nested(value, path):
    for key in path.split("."):
        value = value.get(key) if isinstance(value, dict) else None
    return value


def shown(value):
    return "N/A" if value is None else f"{float(value):.4g}"


def percent_reduction(before, after):
    """Positive means lower/better; negative means the metric increased."""
    if before in (None, 0) or after is None:
        return None
    return 100. * (float(before) - float(after)) / abs(float(before))


def shown_percent(value):
    return "N/A" if value is None else f"{float(value):+.1f}%"


def write_rows(path, rows):
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def event_and_commits(scenario, decisions, repairs):
    runtime = [row.get("event_time") for row in decisions + repairs
               if row.get("event_applied") and row.get("event_time") is not None]
    event_time = min(float(value) for value in runtime) if runtime else scenario.get("event", {}).get("time_seconds")
    commits = [float(row["timestamp"]) for row in repairs if row.get("repair_committed")]
    return event_time, commits


def plot_run(run_dir, output, data_dir):
    scenario = yaml.safe_load((run_dir / "scenario.yaml").read_text())
    metrics = read_json(run_dir / "metrics" / "aggregate_metrics.json")
    trajectory = read_jsonl(run_dir / "features" / "trajectory.jsonl")
    decisions = read_jsonl(run_dir / "features" / "decision_windows.jsonl")
    repairs = read_jsonl(run_dir / "features" / "repairs.jsonl")
    target = scenario.get("event", {}).get("affected_tag_id")
    if target is None or target < 0:
        ids = [row.get("landmark_id") for row in decisions if row.get("landmark_id") is not None]
        target = min(ids) if ids else None
    target_rows = [row for row in decisions if row.get("landmark_id") == target]
    event_time, commits = event_and_commits(scenario, decisions, repairs)

    raw = []
    for row in trajectory:
        raw.append({"record": "robot", "timestamp": row.get("timestamp"),
                    "robot_position_error_m": row.get("trajectory_absolute_error")})
    for row in target_rows:
        raw.append({"record": "landmark", "timestamp": row.get("timestamp"),
                    "landmark_id": target, "landmark_translation_error_m": row.get("translation_error"),
                    "landmark_rotation_error_rad": row.get("rotation_error"),
                    "p_healthy": (row.get("probabilities") or {}).get("healthy"),
                    "p_moved": (row.get("probabilities") or {}).get("moved"),
                    "p_missing": (row.get("probabilities") or {}).get("missing"),
                    "p_occluded_or_degraded": (row.get("probabilities") or {}).get("occluded_or_degraded"),
                    "p_robot_fault": (row.get("probabilities") or {}).get("robot_fault")})
    write_rows(data_dir / f"{run_dir.name}.csv", raw)

    figure, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, constrained_layout=True)
    robot = [(row.get("timestamp"), row.get("trajectory_absolute_error")) for row in trajectory
             if row.get("trajectory_absolute_error") is not None]
    if robot:
        axes[0].plot([x for x, _ in robot], [y for _, y in robot], color="#1f77b4")
    else:
        axes[0].text(.5, .5, "Robot error N/A", ha="center", transform=axes[0].transAxes)
    axes[0].set_ylabel("robot error [m]")

    translation = [(row["timestamp"], row.get("translation_error")) for row in target_rows
                   if row.get("translation_error") is not None]
    rotation = [(row["timestamp"], row.get("rotation_error")) for row in target_rows
                if row.get("rotation_error") is not None]
    if translation:
        axes[1].plot([x for x, _ in translation], [y for _, y in translation],
                     label="translation [m]", color="#2ca02c")
    if rotation:
        axes[1].plot([x for x, _ in rotation], [y for _, y in rotation],
                     label="rotation [rad]", color="#ff7f0e")
    if translation or rotation:
        axes[1].legend(loc="upper right")
    else:
        axes[1].text(.5, .5, "Landmark error N/A", ha="center", transform=axes[1].transAxes)
    axes[1].set_ylabel("landmark error")

    for state, color in (("healthy", "#2ca02c"), ("moved", "#d62728"),
                         ("missing", "#9467bd"),
                         ("occluded_or_degraded", "#ff7f0e"),
                         ("robot_fault", "#1f77b4")):
        points = [(row["timestamp"], (row.get("probabilities") or {}).get(state))
                  for row in target_rows if (row.get("probabilities") or {}).get(state) is not None]
        if points:
            axes[2].plot([x for x, _ in points], [y for _, y in points], label=state, color=color)
    if target_rows:
        axes[2].legend(loc="upper right", ncol=2, fontsize=8)
    else:
        axes[2].text(.5, .5, "Health posterior N/A", ha="center", transform=axes[2].transAxes)
    axes[2].set(xlabel="simulation time [s]", ylabel="state probability", ylim=(0, 1.02))
    for axis in axes:
        if event_time is not None:
            axis.axvline(float(event_time), color="black", linestyle="--", linewidth=1, label="event")
        for commit in commits:
            axis.axvline(commit, color="#17becf", linestyle=":", linewidth=1.5)
        axis.grid(alpha=.2)
    figure.suptitle(f"{run_dir.name} | {scenario['world']} | seed {scenario['seed']}")
    figure.savefig(output / f"{run_dir.name}.png", dpi=160)
    plt.close(figure)
    repair_before = nested(metrics, "repair.position_error_before.rmse")
    repair_after = nested(metrics, "repair.position_error_after.rmse")
    held_out_before = nested(metrics, "repair.held_out_pixel_rmse_before.rmse")
    held_out_after = nested(metrics, "repair.held_out_pixel_rmse_after.rmse")
    recovery_before = nested(metrics, "robot.matched_recovery.before.rmse")
    recovery_after = nested(metrics, "robot.matched_recovery.after.rmse")
    return {"name": run_dir.name, "world": scenario["world"], "seed": scenario["seed"],
            "condition": scenario.get("event", {}).get("label"),
            "ate": nested(metrics, "robot.ate_rmse"),
            "rpe_translation": nested(metrics, "robot.rpe_translation.rmse"),
            "rpe_rotation": nested(metrics, "robot.rpe_rotation_radians.rmse"),
            "landmark_translation": nested(metrics, "landmarks.position.rmse"),
            "landmark_rotation": nested(metrics, "landmarks.orientation_radians.rmse"),
            "detection": nested(metrics, "events.detection_rate"),
            "latency": nested(metrics, "events.mean_latency_seconds"),
            "repair_success": nested(metrics, "repair.repair_success_rate"),
            "repair_before": repair_before,
            "repair_after": repair_after,
            "landmark_improvement_percent": percent_reduction(repair_before, repair_after),
            "held_out_before": held_out_before,
            "held_out_after": held_out_after,
            "held_out_improvement_percent": percent_reduction(held_out_before, held_out_after),
            "recovery_before": recovery_before,
            "recovery_after": recovery_after,
            "robot_improvement_percent": percent_reduction(recovery_before, recovery_after),
            "image": f"{run_dir.name}.png"}


def overview(output, rows):
    names = [row["name"] for row in rows]
    positions = list(range(len(rows)))
    figure, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    for offset, (key, label) in enumerate((("ate", "ATE [m]"),
                                           ("rpe_translation", "translation RPE [m]"),
                                           ("landmark_translation", "landmark RMSE [m]"))):
        axes[0, 0].bar([x + (offset - 1) * .25 for x in positions],
                       [row[key] if row[key] is not None else math.nan for row in rows],
                       .25, label=label)
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].set_ylabel("error")
    axes[0, 0].set_title("Translation accuracy")
    axes[0, 1].bar(positions, [row["rpe_rotation"] if row["rpe_rotation"] is not None else math.nan
                              for row in rows], label="rotation RPE")
    axes[0, 1].bar(positions, [row["landmark_rotation"] if row["landmark_rotation"] is not None else math.nan
                              for row in rows], alpha=.65, label="landmark rotation RMSE")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].set_title("Rotation accuracy [rad]")
    colors = ["#2ca02c" if row["detection"] == 1.0 else "#d62728" if row["detection"] == 0.0
              else "#7f7f7f" for row in rows]
    axes[1, 0].bar(positions, [row["latency"] if row["latency"] is not None else 0 for row in rows],
                   color=colors)
    axes[1, 0].set_title("Detection latency [s] (gray = N/A)")
    pairs = [row for row in rows if row["repair_before"] is not None and row["repair_after"] is not None]
    if pairs:
        for row in pairs:
            axes[1, 1].plot([0, 1], [row["repair_before"], row["repair_after"]], marker="o",
                            label=row["name"])
        axes[1, 1].set_xticks([0, 1], ["before", "after"])
        axes[1, 1].legend(fontsize=7)
    else:
        axes[1, 1].text(.5, .5, "Repair pairs N/A", ha="center")
    axes[1, 1].set_title("Repair translation error [m]")
    for axis in axes.flat:
        if axis is not axes[1, 1]:
            axis.set_xticks(positions, names, rotation=38, ha="right", fontsize=8)
        axis.grid(axis="y", alpha=.2)
    figure.savefig(output / "overview.png", dpi=160)
    plt.close(figure)


def write_html(output, rows):
    cards = []
    for row in rows:
        cards.append(f"""<article><h2>{html.escape(row['name'])}</h2>
<p>{html.escape(row['world'])}; seed {row['seed']}; {html.escape(str(row['condition']))}</p>
<p>ATE {shown(row['ate'])} m | translation RPE {shown(row['rpe_translation'])} m |
rotation RPE {shown(row['rpe_rotation'])} rad | landmark RMSE {shown(row['landmark_translation'])} m |
detection {shown(row['detection'])} | latency {shown(row['latency'])} s | repair {shown(row['repair_success'])}</p>
<p><strong>Percentage changes (positive = improvement):</strong><br>
robot RMSE {shown(row['recovery_before'])} → {shown(row['recovery_after'])} m
(<strong>{shown_percent(row['robot_improvement_percent'])}</strong>) |
held-out pixels {shown(row['held_out_before'])} → {shown(row['held_out_after'])}
(<strong>{shown_percent(row['held_out_improvement_percent'])}</strong>) |
landmark error {shown(row['repair_before'])} → {shown(row['repair_after'])} m
(<strong>{shown_percent(row['landmark_improvement_percent'])}</strong>)</p>
<img src="{html.escape(row['image'])}" alt="Error timeline for {html.escape(row['name'])}"></article>""")
    document = """<!doctype html><meta charset="utf-8"><title>Executed-example error visualizer</title>
<style>body{font:15px system-ui;max-width:1400px;margin:2rem auto;padding:0 1rem;color:#17202a}
.note{background:#eef5ff;padding:1rem;border-radius:.4rem}img{max-width:100%}article{border-top:1px solid #ddd;margin-top:2rem;padding-top:1rem}</style>
<h1>Executed-example error visualizer</h1><p class="note">Dashed lines mark physical event application; dotted cyan lines mark committed repairs.
Unavailable measurements remain N/A. Every plot has a corresponding CSV in <code>data/</code>.</p>
<p><a href="../birds_eye_report/index.html"><strong>Open synchronized bird's-eye truth versus estimate maps</strong></a></p>
<p class="note">Percentage change is <code>100 × (before − after) / before</code>.
Positive values mean error decreased; negative values expose a regression.</p>
<img src="overview.png" alt="Cross-example metric overview">__CARDS__
""".replace("__CARDS__", "".join(cards))
    (output / "index.html").write_text(document)


def generate(result_root, output=None):
    result_root = result_root.resolve()
    output = (output or result_root / "error_visualizer").resolve()
    output.mkdir(parents=True, exist_ok=True)
    data_dir = output / "data"
    data_dir.mkdir(exist_ok=True)
    run_dirs = sorted(path for path in (result_root / "runs").iterdir()
                      if (path / "metrics/aggregate_metrics.json").is_file())
    if not run_dirs:
        raise ValueError(f"no evaluated runs found under {result_root}")
    rows = [plot_run(run_dir, output, data_dir) for run_dir in run_dirs]
    overview(output, rows)
    write_rows(output / "metrics.csv", rows)
    write_html(output, rows)
    return output / "index.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(generate(args.result_root, args.output))


if __name__ == "__main__":
    main()
