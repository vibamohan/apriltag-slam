#!/usr/bin/env python3
"""Materialize auditable CSV artifacts, metrics, plots, and summary for one run."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault("MPLCONFIGDIR", "/tmp/localization-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import evaluate_run, confusion_metrics


def rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def flatten(value, prefix=""):
    output = {}
    for key, item in value.items():
        name = f"{prefix}{key}"
        if isinstance(item, dict):
            output.update(flatten(item, name + "."))
        elif isinstance(item, list):
            output[name] = json.dumps(item, separators=(",", ":"))
        else:
            output[name] = item
    return output


def write_csv(path, values):
    values = [flatten(value) for value in values]
    keys = sorted({key for value in values for key in value})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(values)


def world_landmarks(world_path):
    root = ET.parse(world_path).getroot()
    output = []
    for include in root.findall(".//include"):
        name = include.findtext("name", "")
        if not name.startswith("tag_"):
            continue
        pose = [float(value) for value in include.findtext("pose", "0 0 0 0 0 0").split()]
        output.append({"timestamp": 0.0, "landmark_id": int(name.split("_")[-1]),
                       "true_x": pose[0], "true_y": pose[1], "true_z": pose[2],
                       "true_roll": pose[3], "true_pitch": pose[4], "true_yaw": pose[5],
                       "true_visible": True, "true_corrupted": False,
                       "failure_type": "none", "failure_start_time": None,
                       "failure_end_time": None, "failure_magnitude": 0.0,
                       "truth_source": "generated_world_sdf"})
    return output


def add_event_truth(landmarks, trial):
    event = trial.get("event", {})
    timestamp = event.get("time_seconds")
    tag_id = event.get("affected_tag_id", -1)
    if timestamp is None or tag_id < 0:
        return landmarks
    new_pose = event.get("new_pose_xyz_rpy") or event.get("old_pose_xyz_rpy")
    old_pose = event.get("old_pose_xyz_rpy")
    magnitude = None
    if new_pose and old_pose:
        magnitude = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(new_pose[:3], old_pose[:3])))
    landmarks.append({"timestamp": timestamp, "landmark_id": tag_id,
                      "true_x": new_pose[0] if new_pose else None,
                      "true_y": new_pose[1] if new_pose else None,
                      "true_z": new_pose[2] if new_pose else None,
                      "true_roll": new_pose[3] if new_pose else None,
                      "true_pitch": new_pose[4] if new_pose else None,
                      "true_yaw": new_pose[5] if new_pose else None,
                      "true_visible": event.get("label") not in ("removed", "occluded"),
                      "true_corrupted": event.get("label") != "static",
                      "failure_type": event.get("label"), "failure_start_time": timestamp,
                      "failure_end_time": (timestamp + event["duration_seconds"]
                                           if event.get("duration_seconds") else None),
                      "failure_magnitude": magnitude,
                      "truth_source": "scenario_and_simulator_event"})
    return landmarks


def ablation_rows(decisions):
    temporal = {}
    output = {name: [] for name in ("perception_only", "temporal_only", "graph_only", "combined")}
    for row in sorted(decisions, key=lambda item: (item.get("landmark_id", -1), item["timestamp"])):
        quality = float(row.get("quality_score") or 0.)
        perception_bad = quality < .35
        key = row.get("landmark_id")
        temporal[key] = temporal.get(key, 0) + 1 if perception_bad else 0
        graph_bad = float(row.get("innovation_mahalanobis") or 0.) > 16.8
        predictions = {"perception_only": "moved" if perception_bad else "healthy",
                       "temporal_only": "moved" if temporal[key] >= 3 else "healthy",
                       "graph_only": "moved" if graph_bad else "healthy",
                       "combined": row.get("prediction")}
        for method, prediction in predictions.items():
            derived = dict(row)
            derived["method"] = method
            derived["prediction"] = prediction
            output[method].append(derived)
    return output


def save_figure(figure, path):
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_run(run_dir, trajectory, decisions, landmarks, repairs, ablations):
    plot_dir = run_dir / "plots"
    data_dir = plot_dir / "data"
    plot_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)
    failure_time = run_dir.joinpath("scenario.yaml")
    scenario = yaml.safe_load(failure_time.read_text())
    event_time = scenario.get("event", {}).get("time_seconds")
    repair_times = [row["timestamp"] for row in repairs if row.get("repair_committed")]

    trajectory_with_error = [
        row for row in trajectory if row.get("trajectory_absolute_error") is not None
    ]
    times = [row["timestamp"] for row in trajectory_with_error]
    errors = [row["trajectory_absolute_error"] for row in trajectory_with_error]
    write_csv(data_dir / "robot_error_time.csv", [{"timestamp": t, "position_error": e}
                                                    for t, e in zip(times, errors)])
    fig, axis = plt.subplots(figsize=(7, 3.5))
    axis.plot(times, errors, label="position error")
    if event_time is not None:
        axis.axvline(event_time, color="red", linestyle="--", label="failure")
    for value in repair_times:
        axis.axvline(value, color="green", linestyle=":", label="repair")
    axis.set(xlabel="simulation time [s]", ylabel="robot position error [m]")
    axis.legend()
    save_figure(fig, plot_dir / "robot_position_error_vs_time.pdf")

    for tag_id in sorted({row.get("landmark_id") for row in decisions}):
        selected = [row for row in decisions if row.get("landmark_id") == tag_id]
        if not selected:
            continue
        fig, axis = plt.subplots(figsize=(7, 3.5))
        axis.plot([row["timestamp"] for row in selected],
                  [row.get("translation_error", math.nan) for row in selected], label=f"tag {tag_id}")
        if event_time is not None:
            axis.axvline(event_time, color="red", linestyle="--")
        axis.set(xlabel="simulation time [s]", ylabel="landmark position error [m]")
        axis.legend()
        save_figure(fig, plot_dir / f"landmark_{tag_id}_error_vs_time.pdf")

    if decisions:
        affected_tag_id = scenario.get("event", {}).get("affected_tag_id", 0)
        selected = [row for row in decisions if row.get("landmark_id") == affected_tag_id]
        fig, axis = plt.subplots(figsize=(7, 3.5))
        axis.plot([row["timestamp"] for row in selected],
                  [(row.get("probabilities") or {}).get("healthy", math.nan) for row in selected],
                  label="P(healthy)")
        axis.plot([row["timestamp"] for row in selected],
                  [(row.get("probabilities") or {}).get("moved", math.nan) for row in selected],
                  label="P(moved)")
        if event_time is not None: axis.axvline(event_time, color="red", linestyle="--", label="failure")
        axis.set(xlabel="simulation time [s]", ylabel="health probability", ylim=(0, 1))
        axis.legend()
        save_figure(fig, plot_dir / "health_score_vs_time.pdf")

    paired = [(row.get("truth_pose"), row.get("estimated_pose")) for row in trajectory
              if row.get("truth_pose") and row.get("estimated_pose")]
    if paired:
        fig, axis = plt.subplots(figsize=(5, 5))
        axis.plot([truth["position"][0] for truth, _ in paired],
                  [truth["position"][1] for truth, _ in paired], label="ground truth")
        axis.plot([estimate["position"][0] for _, estimate in paired],
                  [estimate["position"][1] for _, estimate in paired], label="estimate")
        axis.scatter([row["true_x"] for row in landmarks if row["timestamp"] == 0],
                     [row["true_y"] for row in landmarks if row["timestamp"] == 0], marker="s", label="landmarks")
        axis.set_aspect("equal")
        axis.set(xlabel="x [m]", ylabel="y [m]")
        axis.legend()
        save_figure(fig, plot_dir / "world_trajectory.pdf")

    method_metrics = {name: confusion_metrics(values)["unhealthy_binary"]
                      for name, values in ablations.items()}
    write_csv(data_dir / "method_health_metrics.csv",
              [{"method": name, **values} for name, values in method_metrics.items()])
    fig, axis = plt.subplots(figsize=(7, 3.5))
    names = list(method_metrics)
    x = range(len(names))
    width = .25
    for offset, metric in enumerate(("precision", "recall", "f1")):
        axis.bar([value + (offset - 1) * width for value in x],
                 [method_metrics[name].get(metric) or 0 for name in names], width, label=metric)
    axis.set_xticks(list(x), names, rotation=15)
    axis.set_ylim(0, 1)
    axis.legend()
    save_figure(fig, plot_dir / "health_method_comparison.pdf")


def summary_text(metrics):
    def value(path):
        current = metrics
        for key in path.split("."):
            current = current.get(key, {}) if isinstance(current, dict) else None
        if current is None or isinstance(current, dict):
            return "N/A"
        return f"{current:.4g}" if isinstance(current, float) else str(current)
    return "\n".join([
        "LOCALIZATION RESEARCH RUN", "=" * 40,
        f"Health precision: {value('landmark_health.unhealthy_binary.precision')}",
        f"Health recall:    {value('landmark_health.unhealthy_binary.recall')}",
        f"Health F1:        {value('landmark_health.unhealthy_binary.f1')}",
        f"Detection rate:   {value('events.detection_rate')}",
        f"Robot ATE RMSE:   {value('robot.ate_rmse')}",
        f"Landmark RMSE:    {value('landmarks.position.rmse')}",
        f"Repair success:   {value('repair.repair_success_rate')}", ""])


def pose_csv_row(timestamp, pose, prefix):
    if not pose:
        return {"timestamp": timestamp, f"{prefix}_available": False}
    position = pose.get("position", [None] * 3)
    quaternion = pose.get("quaternion_xyzw", [None] * 4)
    return {"timestamp": timestamp, f"{prefix}_available": True,
            f"{prefix}_x": position[0], f"{prefix}_y": position[1],
            f"{prefix}_z": position[2], f"{prefix}_qx": quaternion[0],
            f"{prefix}_qy": quaternion[1], f"{prefix}_qz": quaternion[2],
            f"{prefix}_qw": quaternion[3]}


def landmark_estimate_row(row):
    pose = row.get("estimated_landmark_pose")
    output = {"timestamp": row.get("timestamp"), "landmark_id": row.get("landmark_id"),
              "estimate_available": pose is not None, "health_state": row.get("prediction"),
              "health_score": (row.get("probabilities") or {}).get("healthy"),
              "position_error": row.get("translation_error"),
              "orientation_error_radians": row.get("rotation_error")}
    if pose:
        position, quaternion = pose["position"], pose["quaternion_xyzw"]
        output.update({"estimated_x": position[0], "estimated_y": position[1],
                       "estimated_z": position[2], "estimated_qx": quaternion[0],
                       "estimated_qy": quaternion[1], "estimated_qz": quaternion[2],
                       "estimated_qw": quaternion[3]})
    return output


def evaluate(run_dir):
    feature_dir = run_dir / "features"
    decisions = rows(feature_dir / "decision_windows.jsonl")
    repairs = rows(feature_dir / "repairs.jsonl")
    trajectory = rows(feature_dir / "trajectory.jsonl")
    scenario = yaml.safe_load((run_dir / "scenario.yaml").read_text())
    evaluation = scenario.get("evaluation", {})
    world_path = next((run_dir / "world").glob("*.sdf"))
    landmarks = add_event_truth(world_landmarks(world_path), scenario)
    metrics = evaluate_run(decisions, trajectory, repairs, scenario, evaluation)
    ablations = ablation_rows(decisions)
    metrics["ablations"] = {name: confusion_metrics(values) for name, values in ablations.items()}

    write_csv(run_dir / "ground_truth" / "robot_pose.csv",
              [pose_csv_row(row["timestamp"], row.get("truth_pose"), "true") for row in trajectory])
    write_csv(run_dir / "ground_truth" / "landmarks.csv", landmarks)
    write_csv(run_dir / "ground_truth" / "failures.csv", [scenario.get("event", {})])
    write_csv(run_dir / "estimates" / "robot_pose.csv",
              [pose_csv_row(row["timestamp"], row.get("estimated_pose"), "estimated")
               for row in trajectory])
    write_csv(run_dir / "estimates" / "landmarks.csv",
              [landmark_estimate_row(row) for row in decisions])
    write_csv(run_dir / "estimates" / "health.csv", decisions)
    write_csv(run_dir / "estimates" / "repairs.csv", repairs)
    metric_dir = run_dir / "metrics"
    metric_dir.mkdir(exist_ok=True)
    for name, value in (("robot_metrics", metrics["robot"]), ("landmark_metrics", metrics["landmarks"]),
                        ("health_metrics", metrics["landmark_health"]), ("repair_metrics", metrics["repair"]),
                        ("event_metrics", metrics["events"]), ("aggregate_metrics", metrics)):
        (metric_dir / f"{name}.json").write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    plot_run(run_dir, trajectory, decisions, landmarks, repairs, ablations)
    (run_dir / "summary.txt").write_text(summary_text(metrics))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.run_directory.resolve()), indent=2))


if __name__ == "__main__":
    main()
