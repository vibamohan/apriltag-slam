#!/usr/bin/env python3
"""Sequential, resumable orchestration for the localization research harness."""

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

os.environ.setdefault("MPLCONFIGDIR", "/tmp/localization-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import jsonschema
import yaml


ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "scripts" / "localization_tools.py"
CONFIG = ROOT / "experiments" / "config" / "suites.yaml"
SCHEMA = ROOT / "experiments" / "config" / "scenario.schema.yaml"
RUN_TRIALS = TOOLS
EXTRACT = TOOLS
EVALUATE = ROOT / "experiments" / "evaluation" / "evaluate_run.py"
MILESTONE = ROOT / "src" / "tools" / "evaluation" / "generate_milestone.py"
WORLD_DIR = ROOT / "src" / "simulation" / "worlds"
FAILURE_LOG = ROOT / "notes" / "gazebo-failure-log.md"


def pose_with_offset(pose, axis, magnitude):
    output = list(pose)
    output[axis] += magnitude
    return output


def scenario_case(name, world):
    pose, occluder = world["target_pose"], world["occluder_pose"]
    base = {"camera_noise_stddev": .003, "mutation_enabled": False}
    if name == "healthy":
        return {**base, "event": {"label": "static", "time_seconds": None},
                "expected": {"diagnosis": "healthy", "repair": False}}
    if name == "noisy":
        return {**base, "camera_noise_stddev": .02,
                "event": {"label": "static", "time_seconds": None},
                "expected": {"diagnosis": "healthy", "repair": False}}
    if name.startswith("displaced_"):
        magnitude = int(name.removeprefix("displaced_").removesuffix("cm")) / 100.
        return {**base, "mutation_enabled": True,
                "event": {"label": "translated", "time_seconds": 4., "entity_name": "tag_0",
                          "affected_tag_id": 0, "old_pose_xyz_rpy": pose,
                          "new_pose_xyz_rpy": pose_with_offset(pose, 1, magnitude)},
                "expected": {"diagnosis": "moved", "repair": True}}
    if name.startswith("rotated_"):
        degrees = int(name.removeprefix("rotated_").removesuffix("deg"))
        return {**base, "mutation_enabled": True,
                "event": {"label": "rotated", "time_seconds": 4., "entity_name": "tag_0",
                          "affected_tag_id": 0, "old_pose_xyz_rpy": pose,
                          "new_pose_xyz_rpy": pose_with_offset(pose, 5, math.radians(degrees))},
                "expected": {"diagnosis": "moved", "repair": True}}
    if name == "occluded":
        return {**base, "event": {"label": "occluded", "time_seconds": 4.,
                                   "duration_seconds": 8., "entity_name": "occluder",
                                   "affected_tag_id": 0, "old_pose_xyz_rpy": pose,
                                   "new_pose_xyz_rpy": pose,
                                   "entity_pose_xyz_rpy": occluder},
                "expected": {"diagnosis": "occluded_or_degraded", "repair": False}}
    if name == "removed":
        return {**base, "event": {"label": "removed", "time_seconds": 4.,
                                   "entity_name": "tag_0", "affected_tag_id": 0,
                                   "old_pose_xyz_rpy": pose, "new_pose_xyz_rpy": pose},
                "expected": {"diagnosis": "missing", "repair": False}}
    if name == "robot_fault":
        return {**base, "event": {"label": "robot_pose_fault", "time_seconds": 4.,
                                   "duration_seconds": 8.,
                                   "odometry_fault": {"x_bias": .35, "y_bias": -.1,
                                                      "yaw_bias": .12}},
                "expected": {"diagnosis": "robot_fault", "repair": False}}
    raise ValueError(f"unknown scenario template: {name}")


def validate_scenario(scenario):
    jsonschema.validate(scenario, yaml.safe_load(SCHEMA.read_text()))
    trajectory = scenario.get("trajectory_config", "trajectory_baseline.yaml")
    if not (ROOT / "src" / "simulation" / "config" / trajectory).is_file():
        raise ValueError(f"trajectory configuration does not exist: {trajectory}")
    event = scenario.get("event", {})
    if event.get("label") == "robot_pose_fault":
        if event.get("affected_tag_id", -1) != -1:
            raise ValueError("robot-pose fault must not identify an affected landmark")
        if any(name in event for name in ("old_pose_xyz_rpy", "new_pose_xyz_rpy")):
            raise ValueError("robot-pose fault must not publish landmark pose truth")
        if not event.get("odometry_fault"):
            raise ValueError("robot-pose fault requires odometry_fault parameters")
        return
    if event.get("label") not in ("translated", "rotated", "removed"):
        return
    entity = event.get("entity_name", "")
    old_pose = event.get("old_pose_xyz_rpy")
    if not entity.startswith("tag_") or old_pose is None:
        raise ValueError("landmark mutation requires entity_name and old_pose_xyz_rpy")
    world_path = WORLD_DIR / f"{scenario['world']}.sdf"
    root = ET.parse(world_path).getroot()
    include = next((item for item in root.findall(".//include")
                    if item.findtext("name") == entity), None)
    if include is None:
        raise ValueError(f"{entity} does not exist in {scenario['world']}")
    world_pose = [float(value) for value in include.findtext("pose").split()]
    maximum_error = max(abs(float(a) - float(b)) for a, b in zip(old_pose, world_pose))
    if maximum_error > 1e-3:
        raise ValueError(
            f"configured old pose for {entity} disagrees with {scenario['world']} "
            f"(max component error {maximum_error:.6g})")


def generate_suite(name, seed_override=None):
    config = yaml.safe_load(CONFIG.read_text())
    if name not in config["suites"]:
        raise ValueError(f"unknown suite {name!r}; choose {', '.join(config['suites'])}")
    suite = config["suites"][name]
    if "scenario_files" in suite:
        scenarios = []
        for index, relative in enumerate(suite["scenario_files"]):
            path = CONFIG.parent / relative
            scenario = yaml.safe_load(path.read_text())
            scenario["evaluation"] = {
                **copy.deepcopy(config["defaults"]["evaluation"]),
                **scenario.get("evaluation", {})}
            if seed_override is not None:
                scenario["seed"] = seed_override + index
            validate_scenario(scenario)
            scenarios.append(scenario)
        names = [item["name"] for item in scenarios]
        seeds = [item["seed"] for item in scenarios]
        if len(names) != len(set(names)) or len(seeds) != len(set(seeds)):
            raise ValueError(f"suite {name!r} requires unique scenario names and seeds")
        return config["defaults"], scenarios
    scenarios = []
    index = 0
    for world_name in suite["worlds"]:
        world = config["worlds"][world_name]
        for template in suite["scenarios"]:
            for repetition in range(suite["repetitions"]):
                case = scenario_case(template, world)
                seed = (seed_override + index if seed_override is not None
                        else 10000 + index + repetition)
                scenario = {"name": f"{world_name}_{template}_{repetition:02d}",
                            "seed": seed, "duration": config["defaults"]["duration"],
                            "world": world_name, "split": world["split"],
                            "trajectory_config": world.get("trajectory_config", "trajectory_baseline.yaml"),
                            "evaluation": copy.deepcopy(config["defaults"]["evaluation"]), **case}
                validate_scenario(scenario)
                scenarios.append(scenario)
                index += 1
    return config["defaults"], scenarios


def custom_scenario(path, seed_override=None):
    config = yaml.safe_load(CONFIG.read_text())
    scenario = yaml.safe_load(path.read_text())
    scenario["evaluation"] = {
        **copy.deepcopy(config["defaults"]["evaluation"]),
        **scenario.get("evaluation", {})}
    if seed_override is not None:
        scenario["seed"] = seed_override
    validate_scenario(scenario)
    return config["defaults"], [scenario]


def replicate_scenarios(scenarios, repetitions):
    if repetitions == 1:
        return scenarios
    replicated = []
    for scenario in scenarios:
        for repetition in range(repetitions):
            item = copy.deepcopy(scenario)
            item["name"] = f"{scenario['name']}_seed_{repetition:02d}"
            item["seed"] = scenario["seed"] + repetition * 100000
            replicated.append(item)
    return replicated


def trial_manifest(defaults, scenario):
    split = {"development": "train", "validation": "validation", "final": "test"}.get(
        scenario.get("split", "development"), "train")
    trial = {"id": scenario["name"].lower().replace("-", "_"), "world": scenario["world"],
             "seed": scenario["seed"], "condition": scenario["name"], "split": split,
             "camera_noise_stddev": scenario.get("camera_noise_stddev", .003),
             "mutation_enabled": scenario.get("mutation_enabled", False),
             "repair_strategy": scenario.get("repair_strategy", "new_landmark_epoch"),
             "repair_region_policy": scenario.get(
                 "repair_region_policy", "connected_poses"),
             "observation_robust_model": scenario.get(
                 "observation_robust_model", "least_squares"),
             "observation_robust_scale": scenario.get("observation_robust_scale", 1.0),
             "event": scenario["event"], "expected": scenario["expected"],
             "trajectory_config": scenario.get("trajectory_config", "trajectory_baseline.yaml"),
             # Offline qualification deliberately trades wall time for complete
             # simulated-time vision evidence on software-rendered VMs.
             "simulation_real_time_factor": scenario.get("simulation_real_time_factor", .01),
             "require_vision_rate": scenario.get("require_vision_rate", True),
             "evaluation": scenario["evaluation"]}
    return {"schema_version": 2, "name": scenario["name"],
            "duration_seconds": scenario["duration"], "topics": defaults["topics"],
            "required_topics": defaults["required_topics"], "trials": [trial]}


def git_metadata():
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                              capture_output=True, check=False).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, text=True,
                                capture_output=True).stdout)
    return revision, dirty


def append_gazebo_log(scenario, run_dir, result, metrics=None, reason=None):
    """Append one auditable entry for every Gazebo run summarized by this harness."""
    def value(path):
        return nested(metrics or {}, path)

    def shown(item):
        return "N/A" if item is None else str(item)

    event = scenario.get("event", {})
    repair = (metrics or {}).get("repair", {})
    robot = (metrics or {}).get("robot", {})
    recovery = robot.get("matched_recovery", {})
    health = (metrics or {}).get("landmark_health", {})
    binary = health.get("unhealthy_binary", {})
    attempts = repair.get("attempt_count")
    commits = repair.get("committed_count")
    rollbacks = repair.get("rollback_count")
    statuses = attempts
    process_reason = "N/A because recording, extraction, and evaluation completed"
    if reason:
        process_reason = reason
    proposal_reason = (
        "N/A because the independent extractor records terminal repair statuses but does "
        "not materialize /repair_proposals as a separate feature count")
    if metrics is None:
        metric_reason = "N/A because no validated metric summary was produced"
        repair_reason = "N/A because no validated repair summary was produced"
    else:
        metric_reason = "N/A only where the required event or measurement did not occur"
        repair_reason = (
            "N/A where no repair was expected/proposed/committed; missing values are not zero")
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    trajectory = scenario.get("trajectory_config", "trajectory_baseline.yaml")
    mutation = "enabled" if scenario.get("mutation_enabled", False) else "disabled"
    event_name = event.get("label", "unknown")
    text = f"""

## {timestamp} — mentor demo {scenario['name']}

Result: {result}

Artifacts: `{run_dir.resolve()}`

Configuration: `{scenario['world']}`; scenario/failure `{event_name}`; seed
`{scenario['seed']}`; duration `{scenario['duration']} s`; trajectory `{trajectory}`;
mutation `{mutation}`.

Output summary

- Runs: `{'1/1' if metrics is not None else '0/1'}`; failed-run count `{'0' if metrics is not None else '1'}`; process failure reason: {process_reason}.
- Health precision `{shown(binary.get('precision'))}`; recall `{shown(binary.get('recall'))}`; F1 `{shown(binary.get('f1'))}`; false degradation `{shown(health.get('false_degradation_rate'))}`. {metric_reason}.
- Detection rate `{shown(value('events.detection_rate'))}`; latency `{shown(value('events.mean_latency_seconds'))}`. {metric_reason}.
- Landmark position RMSE `{shown(value('landmarks.position.rmse'))}`; robot ATE/RMSE `{shown(value('robot.ate_rmse'))}`; translational RPE RMSE `{shown(value('robot.rpe_translation.rmse'))}`; rotational RPE RMSE `{shown(value('robot.rpe_rotation_radians.rmse'))}`. {metric_reason}.
- Repair proposals `{proposal_reason}`; statuses `{shown(statuses)}`; attempts `{shown(attempts)}`; commits `{shown(commits)}`; rejections/rollbacks `{shown(rollbacks)}`; success `{shown(repair.get('repair_success_rate'))}`; latency `{shown(value('repair.repair_latency_seconds.median'))}`. {repair_reason}.
- Pose-matched recovery support `{shown(recovery.get('sample_count'))}`/`{shown(recovery.get('minimum_sample_count'))}`; supported `{shown(recovery.get('supported'))}`; before `{shown(value('robot.matched_recovery.before.rmse'))}`; after `{shown(value('robot.matched_recovery.after.rmse'))}`; improvement `{shown(robot.get('post_repair_rmse_improvement'))}`; unsupported reason `{shown(recovery.get('unsupported_reason'))}`. {repair_reason}.

Observed failure or limitation

- {reason or 'This is one predeclared single-seed case study; execution success alone is not statistical validation.'}

Meaning

- The artifact supports only a preliminary case-specific interpretation. Aggregate manuscript claims require independent multi-seed qualification.

Next steps

1. Retain this exact bag, manifest, CSV files, plots, metrics, and logs in the milestone package.
2. Verification pass condition: the eleven-case dashboard reports this outcome exactly and reproduces all available values without converting N/A to zero.
"""
    with FAILURE_LOG.open("a") as stream:
        stream.write(text)


def case_result(scenario, metrics):
    """Classify scientific case outcome separately from process completion."""
    expected = scenario.get("expected", {})
    event = metrics.get("events", {})
    repair = metrics.get("repair", {})
    health = metrics.get("landmark_health", {})
    if expected.get("diagnosis") == "healthy":
        passed = (event.get("false_diagnosis_count") == 0 and
                  health.get("false_degradation_rate") is not None and
                  health["false_degradation_rate"] <= .05 and
                  repair.get("committed_count") == 0)
    elif expected.get("repair"):
        recovery = metrics.get("robot", {}).get("matched_recovery", {})
        improvement = metrics.get("robot", {}).get("post_repair_rmse_improvement")
        passed = (event.get("detection_rate") == 1.0 and
                  repair.get("repair_success_rate") == 1.0 and
                  repair.get("absolute_accuracy_nonworsening_rate") == 1.0 and
                  recovery.get("supported") is True and
                  improvement is not None and improvement >= 0.0)
    else:
        passed = (event.get("detection_rate") == 1.0 and
                  repair.get("committed_count") == 0)
    return "PASS" if passed else "PARTIAL"


def prepare_run_artifacts(run_dir, scenario):
    (run_dir / "world").mkdir(exist_ok=True)
    preserved_world = run_dir / "world" / f"{scenario['world']}.sdf"
    if not preserved_world.exists():
        shutil.copy2(WORLD_DIR / f"{scenario['world']}.sdf", preserved_world)
    (run_dir / "scenario.yaml").write_text(yaml.safe_dump(scenario, sort_keys=False))
    if not (run_dir / "rosbag").exists() and (run_dir / "bag").exists():
        (run_dir / "rosbag").symlink_to("bag", target_is_directory=True)
    logs = run_dir / "logs"
    logs.mkdir(exist_ok=True)
    for name in ("simulation.log", "recorder.log"):
        if (run_dir / name).exists() and not (logs / name).exists():
            (logs / name).symlink_to(Path("..") / name)


def evaluate_one(run_dir):
    if not (run_dir / "features").exists():
        subprocess.run([sys.executable, str(EXTRACT), str(run_dir)], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(EVALUATE), str(run_dir)], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    return json.loads((run_dir / "metrics" / "aggregate_metrics.json").read_text())


def nested(metrics, path):
    value = metrics
    for key in path.split("."):
        value = value.get(key) if isinstance(value, dict) else None
    return value


def available_mean(values):
    values = [float(value) for value in values if value is not None]
    return sum(values) / len(values) if values else None


def aggregate(root, records):
    suite_manifest = yaml.safe_load((root / "suite_manifest.yaml").read_text())
    suite_name = suite_manifest.get("suite")
    preliminary = suite_name == "mentor_demo" and suite_manifest.get("repetitions", 1) < 3
    successful = [record for record in records if record["status"] == "completed"]
    metrics = [record["metrics"] for record in successful]

    def average(path):
        values = [nested(value, path) for value in metrics]
        return available_mean(values)

    def variability(path):
        values = [nested(value, path) for value in metrics]
        values = [float(value) for value in values if value is not None]
        if not values:
            return {"count": 0, "mean": None, "median": None, "stddev": None,
                    "bootstrap_95": {"lower": None, "upper": None}}
        ordered = sorted(values)
        median = ordered[len(ordered)//2] if len(ordered) % 2 else .5 * (
            ordered[len(ordered)//2-1] + ordered[len(ordered)//2])
        center = available_mean(values)
        stddev = (math.sqrt(sum((value-center)**2 for value in values)/(len(values)-1))
                  if len(values) > 1 else 0.)
        rng = random.Random(f"localization-harness:{path}")
        samples = sorted(sum(rng.choice(values) for _ in values)/len(values) for _ in range(2000))
        interval = ({"lower": None, "upper": None,
                     "reason": "not estimated for heterogeneous single-seed case studies"}
                    if preliminary else
                    {"lower": samples[int(.025*len(samples))],
                     "upper": samples[int(.975*len(samples))-1]})
        return {"count": len(values), "mean": center, "median": median, "stddev": stddev,
                "bootstrap_95": interval}
    output = {"schema_version": 2, "run_count": len(records),
              "evidence_label": ("preliminary_single_seed_case_studies" if preliminary
                                 else "experiment_suite"),
              "successful_count": len(successful), "failed_count": len(records) - len(successful),
              "failures": [{"experiment_id": record["id"], "reason": record.get("reason")}
                           for record in records if record["status"] != "completed"],
              "landmark_health": {"precision": average("landmark_health.unhealthy_binary.precision"),
                                  "recall": average("landmark_health.unhealthy_binary.recall"),
                                  "f1": average("landmark_health.unhealthy_binary.f1"),
                                  "moved_average_precision": average("landmark_health.moved_average_precision"),
                                  "false_degradation_rate": average("landmark_health.false_degradation_rate")},
              "failure_detection": {"detection_rate": average("events.detection_rate"),
                                    "mean_latency_seconds": average("events.mean_latency_seconds")},
              "landmark_estimation": {"position_rmse": average("landmarks.position.rmse"),
                                      "position_p95": average("landmarks.position.p95")},
              "robot_localization": {"position_rmse": average("robot.position.rmse"),
                                     "orientation_rmse": average("robot.orientation_radians.rmse"),
                                     "ate": average("robot.ate_rmse"),
                                     "rpe_translation_rmse": average("robot.rpe_translation.rmse"),
                                     "rpe_rotation_rmse": average("robot.rpe_rotation_radians.rmse")},
              "repair": {"success_rate": average("repair.repair_success_rate"),
                         "false_repair_rate": average("repair.unnecessary_repair_rate"),
                         "median_latency": average("repair.repair_latency_seconds.median"),
                         "local_optimization_seconds": average("repair.local_optimization_seconds.mean"),
                         "global_optimization_seconds": average("repair.global_optimization_seconds.mean"),
                         "local_to_global_runtime_ratio": average("repair.local_to_global_runtime_ratio.mean"),
                         "localized_graph_fraction": average("repair.localized_graph_fraction.mean")},
              "localization_recovery": {"before_rmse": average("robot.matched_recovery.before.rmse"),
                                        "after_rmse": average("robot.matched_recovery.after.rmse"),
                                        "improvement": average("robot.post_repair_rmse_improvement")},
              "variability": {path: variability(path) for path in (
                  "landmark_health.unhealthy_binary.f1", "events.detection_rate",
                  "landmarks.position.rmse", "robot.position.rmse",
                  "repair.repair_success_rate")}}
    output["case_results"] = [{
        "experiment_id": record["id"], "status": record["status"],
        "world": record["scenario"]["world"], "seed": record["scenario"]["seed"],
        "condition": record["scenario"].get("event", {}).get("label"),
        "expected_diagnosis": record["scenario"].get("expected", {}).get("diagnosis"),
        "scientific_result": (case_result(record["scenario"], record["metrics"])
                              if record["status"] == "completed" else "FAIL"),
        "artifact": str((root / "runs" / record["id"]).resolve()),
        "ate_rmse": nested(record.get("metrics", {}), "robot.ate_rmse"),
        "rpe_translation_rmse": nested(record.get("metrics", {}), "robot.rpe_translation.rmse"),
        "rpe_rotation_rmse": nested(record.get("metrics", {}), "robot.rpe_rotation_radians.rmse"),
        "landmark_rmse": nested(record.get("metrics", {}), "landmarks.position.rmse"),
        "detection_rate": nested(record.get("metrics", {}), "events.detection_rate"),
        "detection_latency_seconds": nested(record.get("metrics", {}), "events.mean_latency_seconds"),
        "repair_success": nested(record.get("metrics", {}), "repair.repair_success_rate"),
        "false_repair_count": nested(record.get("metrics", {}), "repair.false_repair_count"),
    } for record in records]
    methods = ("perception_only", "temporal_only", "graph_only", "combined")
    output["methods"] = {}
    for method in methods:
        output["methods"][method] = {}
        for metric in ("precision", "recall", "f1"):
            values = [nested(item, f"ablations.{method}.unhealthy_binary.{metric}")
                      for item in metrics]
            output["methods"][method][metric] = available_mean(values)
    metric_dir = root / "metrics"
    metric_dir.mkdir(exist_ok=True)
    (metric_dir / "aggregate_metrics.json").write_text(json.dumps(output, indent=2) + "\n")
    make_aggregate_plots(root, successful)
    summary = format_summary(output, root)
    (root / "summary.txt").write_text(summary)
    print(summary)
    return output


def save_figure(figure, path):
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def method_comparison(records, table_dir, plot_dir):
    methods = ("perception_only", "temporal_only", "graph_only", "combined")
    method_rows = []
    for method in methods:
        row = {"method": method}
        for metric in ("precision", "recall", "f1"):
            values = [nested(record["metrics"], f"ablations.{method}.unhealthy_binary.{metric}")
                      for record in records]
            row[metric] = available_mean(values)
        method_rows.append(row)
    with (table_dir / "method_comparison.csv").open("w") as stream:
        stream.write("method,precision,recall,f1\n")
        for row in method_rows:
            stream.write(f"{row['method']},{row['precision']},{row['recall']},{row['f1']}\n")
    figure, axis = plt.subplots(figsize=(7, 3.5))
    x_positions = range(len(methods))
    width = .25
    for offset, metric in enumerate(("precision", "recall", "f1")):
        axis.bar([value + (offset - 1) * width for value in x_positions],
                 [row[metric] or 0 for row in method_rows], width, label=metric)
    axis.set_xticks(list(x_positions), methods, rotation=15)
    axis.set_ylim(0, 1)
    axis.legend()
    save_figure(figure, plot_dir / "health_method_comparison.pdf")


def sweep_plots(records, data_dir, plot_dir):
    plot_specs = [
        ("detection_rate_vs_severity", "failure_magnitude", "events.detection_rate", "severity [m]", "detection rate"),
        ("false_positive_rate_vs_noise", "camera_noise_stddev", "landmark_health.false_degradation_rate", "camera noise stddev", "false-positive rate"),
        ("repair_success_vs_corrupted_landmarks", "corrupted_landmark_count", "repair.repair_success_rate", "corrupted landmarks", "repair success rate"),
        ("performance_vs_robot_pose_noise", "robot_pose_noise", "robot.position.rmse", "robot pose perturbation [m]", "position RMSE [m]"),
    ]
    for filename, x_name, metric_path, xlabel, ylabel in plot_specs:
        points = []
        for record in records:
            scenario = record["scenario"]
            event = scenario.get("event", {})
            if x_name == "failure_magnitude":
                old, new = event.get("old_pose_xyz_rpy"), event.get("new_pose_xyz_rpy")
                x = math.sqrt(sum((a-b)**2 for a,b in zip(old[:3],new[:3]))) if old and new else None
            elif x_name == "camera_noise_stddev":
                x = scenario.get("camera_noise_stddev")
            elif x_name == "corrupted_landmark_count":
                x = int(scenario["expected"]["diagnosis"] != "healthy")
            else:
                x = abs((event.get("odometry_fault") or {}).get("x_bias", 0.))
            y = nested(record["metrics"], metric_path)
            if x is not None and y is not None:
                points.append((x, y))
        with (data_dir / f"{filename}.csv").open("w") as stream:
            stream.write(f"{x_name},value\n" + "".join(f"{x},{y}\n" for x,y in points))
        figure, axis = plt.subplots(figsize=(5.5, 3.5))
        if points:
            axis.scatter([x for x, _ in points], [y for _, y in points])
        else:
            axis.text(.5, .5, "No applicable measured data", ha="center",
                      transform=axis.transAxes)
        axis.set(xlabel=xlabel, ylabel=ylabel)
        save_figure(figure, plot_dir / f"{filename}.pdf")


def repair_plots(records, plot_dir):
    latencies = [nested(record["metrics"], "events.mean_latency_seconds") for record in records]
    latencies = [value for value in latencies if value is not None]
    figure, axis = plt.subplots(figsize=(5.5, 3.5))
    if latencies:
        axis.hist(latencies, bins=min(10, len(latencies)))
    else:
        axis.text(.5, .5, "No detected events", ha="center", transform=axis.transAxes)
    axis.set(xlabel="detection latency [s]", ylabel="events")
    save_figure(figure, plot_dir / "detection_latency_distribution.pdf")
    pairs = [(nested(record["metrics"], "repair.position_error_before.rmse"),
              nested(record["metrics"], "repair.position_error_after.rmse")) for record in records]
    pairs = [(before, after) for before, after in pairs
             if before is not None and after is not None]
    figure, axis = plt.subplots(figsize=(4.5, 4))
    if pairs:
        axis.scatter([before for before, _ in pairs], [after for _, after in pairs])
        limit = max(max(pair) for pair in pairs)
        axis.plot([0, limit], [0, limit], "--")
    else:
        axis.text(.5, .5, "No committed repairs with estimates", ha="center",
                  transform=axis.transAxes)
    axis.set(xlabel="before repair error [m]", ylabel="after repair error [m]")
    save_figure(figure, plot_dir / "localization_before_vs_after_repair.pdf")


def scenario_results(records):
    scenario_rows = []
    for record in records:
        metric = record["metrics"]
        scenario_rows.append({
            "scenario": record["id"], "world": record["scenario"]["world"],
            "seed": record["scenario"]["seed"],
            "scientific_result": case_result(record["scenario"], metric),
            "ate_rmse_m": nested(metric, "robot.ate_rmse"),
            "rpe_translation_rmse_m": nested(metric, "robot.rpe_translation.rmse"),
            "rpe_rotation_rmse_rad": nested(metric, "robot.rpe_rotation_radians.rmse"),
            "landmark_rmse_m": nested(metric, "landmarks.position.rmse"),
            "detection_latency_seconds": nested(metric, "events.mean_latency_seconds"),
            "repair_success": nested(metric, "repair.repair_success_rate"),
            "localized_graph_fraction": nested(metric, "repair.localized_graph_fraction.mean"),
            "local_optimization_seconds": nested(metric, "repair.local_optimization_seconds.mean"),
            "global_optimization_seconds": nested(metric, "repair.global_optimization_seconds.mean"),
        })
    return scenario_rows


def scenario_accuracy_plot(scenario_rows, plot_dir):
    names = [row["scenario"] for row in scenario_rows]
    fig, axis = plt.subplots(figsize=(10, 5))
    positions = list(range(len(names)))
    metric_specs = (("ate_rmse_m", "ATE"), ("rpe_translation_rmse_m", "RPE"),
                    ("landmark_rmse_m", "landmark"))
    width = .25
    for offset, (key, label) in enumerate(metric_specs):
        values = [float(row[key]) if row[key] is not None else math.nan for row in scenario_rows]
        axis.bar([position + (offset - 1) * width for position in positions],
                 values, width, label=label)
    axis.set_xticks(positions, names, rotation=40, ha="right")
    axis.set_ylabel("RMSE [m]")
    axis.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "scenario_accuracy_comparison.pdf")
    fig.savefig(plot_dir / "scenario_accuracy_comparison.png", dpi=170)
    plt.close(fig)


def runtime_plot(scenario_rows, plot_dir):
    runtime = [row for row in scenario_rows
               if row["localized_graph_fraction"] is not None and
               row["local_optimization_seconds"] is not None]
    fig, axis = plt.subplots(figsize=(5.5, 4))
    if runtime:
        axis.scatter([row["localized_graph_fraction"] for row in runtime],
                     [row["local_optimization_seconds"] for row in runtime])
        for row in runtime:
            axis.annotate(row["scenario"],
                          (row["localized_graph_fraction"], row["local_optimization_seconds"]),
                          fontsize=7)
    else:
        axis.text(.5, .5, "Repair runtime measurements N/A", ha="center",
                  transform=axis.transAxes)
    axis.set(xlabel="localized graph fraction", ylabel="local optimization [s]")
    fig.tight_layout()
    fig.savefig(plot_dir / "runtime_vs_graph_fraction.pdf")
    plt.close(fig)


def diagnosis_confusion_plot(records, plot_dir):
    labels = ["healthy", "moved", "robot_fault", "missing", "occluded_or_degraded"]
    matrix = [[0 for _ in labels] for _ in labels]
    for record in records:
        for key, count in (nested(record["metrics"], "landmark_health.confusion_matrix") or {}).items():
            truth, prediction = key.split("->", 1)
            if truth in labels and prediction in labels:
                matrix[labels.index(truth)][labels.index(prediction)] += int(count)
    fig, axis = plt.subplots(figsize=(6.5, 5.5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set(xlabel="predicted", ylabel="true")
    for row in range(len(labels)):
        for column in range(len(labels)):
            axis.text(column, row, str(matrix[row][column]), ha="center", va="center")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(plot_dir / "diagnosis_confusion_matrix.pdf")
    fig.savefig(plot_dir / "diagnosis_confusion_matrix.png", dpi=170)
    plt.close(fig)


def make_aggregate_plots(root, records):
    plot_dir = root / "plots"
    data_dir = plot_dir / "data"
    table_dir = root / "tables"
    for directory in (plot_dir, data_dir, table_dir):
        directory.mkdir(exist_ok=True)

    method_comparison(records, table_dir, plot_dir)
    sweep_plots(records, data_dir, plot_dir)
    repair_plots(records, plot_dir)
    rows = scenario_results(records)
    with (table_dir / "scenario_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["scenario"])
        writer.writeheader()
        writer.writerows(rows)
    scenario_accuracy_plot(rows, plot_dir)
    runtime_plot(rows, plot_dir)
    diagnosis_confusion_plot(records, plot_dir)


def fmt(value):
    return "N/A" if value is None else f"{value:.4g}" if isinstance(value, float) else str(value)


def format_summary(value, root):
    return f"""============================================================
LOCALIZATION RESEARCH EVALUATION
============================================================

Runs
  Total:                    {value['run_count']}
  Successful:               {value['successful_count']}
  Failed:                   {value['failed_count']}

LANDMARK HEALTH
  Precision:                {fmt(value['landmark_health']['precision'])}
  Recall:                   {fmt(value['landmark_health']['recall'])}
  F1:                       {fmt(value['landmark_health']['f1'])}
  False degradation rate:   {fmt(value['landmark_health']['false_degradation_rate'])}

FAILURE DETECTION
  Detection rate:           {fmt(value['failure_detection']['detection_rate'])}
  Mean latency:             {fmt(value['failure_detection']['mean_latency_seconds'])}

LANDMARK ESTIMATION
  Position RMSE:            {fmt(value['landmark_estimation']['position_rmse'])}
  95th percentile:          {fmt(value['landmark_estimation']['position_p95'])}

ROBOT LOCALIZATION
  Position RMSE:            {fmt(value['robot_localization']['position_rmse'])}
  Orientation RMSE:         {fmt(value['robot_localization']['orientation_rmse'])}
  ATE:                      {fmt(value['robot_localization']['ate'])}
  Translation RPE RMSE:     {fmt(value['robot_localization']['rpe_translation_rmse'])}
  Rotation RPE RMSE:        {fmt(value['robot_localization']['rpe_rotation_rmse'])}

REPAIR
  Repair success rate:      {fmt(value['repair']['success_rate'])}
  False repair rate:        {fmt(value['repair']['false_repair_rate'])}
  Median repair latency:    {fmt(value['repair']['median_latency'])}

LOCALIZATION RECOVERY
  RMSE during failure:      {fmt(value['localization_recovery']['before_rmse'])}
  RMSE after repair:        {fmt(value['localization_recovery']['after_rmse'])}
  Improvement:              {fmt(value['localization_recovery']['improvement'])}

============================================================
RESULTS
============================================================

{root}
"""


def run_suite(args):
    if args.resume:
        result_root = args.resume.resolve()
        manifest = yaml.safe_load((result_root / "suite_manifest.yaml").read_text())
        defaults, scenarios = manifest["defaults"], manifest["scenarios"]
    else:
        defaults, scenarios = (custom_scenario(args.scenario.resolve(), args.seed)
                               if args.scenario else generate_suite(args.suite, args.seed))
        scenarios = replicate_scenarios(scenarios, args.repetitions)
        if args.allow_unqualified_vision:
            for scenario in scenarios:
                scenario["require_vision_rate"] = False
        if args.validate_only:
            print(json.dumps({
                "suite": args.suite or "custom", "scenario_count": len(scenarios),
                "names": [item["name"] for item in scenarios],
                "seeds": [item["seed"] for item in scenarios],
                "valid": True}, indent=2))
            return 0
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        result_root = (args.output or ROOT / "results" / f"{stamp}_{args.suite or 'custom'}").resolve()
        result_root.mkdir(parents=True, exist_ok=False)
        revision, dirty = git_metadata()
        manifest = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                    "suite": args.suite or "custom", "git_commit": revision,
                    "repetitions": args.repetitions,
                    "working_tree_dirty": dirty, "ros_distribution": os.environ.get("ROS_DISTRO"),
                    "sequential_execution": True, "defaults": defaults, "scenarios": scenarios}
        (result_root / "suite_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    run_root = result_root / "runs"
    run_root.mkdir(exist_ok=True)
    records = []
    for scenario in scenarios:
        run_id = scenario["name"].lower().replace("-", "_")
        run_dir = run_root / run_id
        marker = run_dir / "COMPLETED"
        if marker.exists():
            records.append({"id": run_id, "status": "completed", "scenario": scenario,
                            "metrics": json.loads((run_dir / "metrics" / "aggregate_metrics.json").read_text())})
            continue
        manifest_path = result_root / ".manifests" / f"{run_id}.json"
        manifest_path.parent.mkdir(exist_ok=True)
        manifest_path.write_text(json.dumps(trial_manifest(defaults, scenario), indent=2) + "\n")
        started = time.monotonic()
        try:
            if run_dir.exists():
                raise RuntimeError("partial run exists; preserve it and choose a new output or inspect failure")
            subprocess.run([sys.executable, str(RUN_TRIALS), str(manifest_path), str(run_root),
                            "--trial", run_id], cwd=ROOT, check=True)
            prepare_run_artifacts(run_dir, scenario)
            revision, dirty = git_metadata()
            experiment_manifest = {"experiment_id": run_id,
                                   "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                   "git_commit": revision, "working_tree_dirty": dirty,
                                   "random_seed": scenario["seed"], "world": scenario["world"],
                                   "scenario": scenario["name"], "robot": {"trajectory": scenario.get("trajectory_config", "trajectory_baseline.yaml")},
                                   "noise": {"camera_stddev": scenario.get("camera_noise_stddev", .003)},
                                   "failure_injections": [scenario["event"]],
                                   "evaluation_parameters": scenario["evaluation"],
                                   "software_environment": {"ros_distribution": os.environ.get("ROS_DISTRO"),
                                                            "python": sys.version.split()[0]},
                                   "wall_clock_seconds": time.monotonic() - started}
            (run_dir / "experiment_manifest.yaml").write_text(yaml.safe_dump(experiment_manifest, sort_keys=False))
            metrics = evaluate_one(run_dir)
            marker.write_text(datetime.now(timezone.utc).isoformat() + "\n")
            records.append({"id": run_id, "status": "completed", "scenario": scenario, "metrics": metrics})
            append_gazebo_log(scenario, run_dir, case_result(scenario, metrics), metrics=metrics)
        except Exception as error:
            run_dir.mkdir(parents=True, exist_ok=True)
            prepare_run_artifacts(run_dir, scenario)
            (run_dir / "FAILED.json").write_text(json.dumps({"reason": str(error),
                "timestamp_utc": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")
            records.append({"id": run_id, "status": "failed", "scenario": scenario, "reason": str(error)})
            append_gazebo_log(scenario, run_dir, "FAIL", reason=str(error))
            print(f"FAILED {run_id}: {error}", file=sys.stderr)
    aggregate(result_root, records)
    if manifest.get("suite") == "mentor_demo":
        subprocess.run([sys.executable, str(MILESTONE), str(result_root)],
                       cwd=ROOT, check=True)
    return 1 if any(record["status"] == "failed" for record in records) else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("trajectory_diversity", "mentor_demo",
                                            "partial_fix_verification",
                                            "occlusion_reappearance_training", "smoke",
                                            "standard", "full"))
    parser.add_argument("--scenario", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repetitions", type=int, default=1,
                        help="repeat every selected scenario with deterministic disjoint seeds")
    parser.add_argument("--allow-unqualified-vision", action="store_true",
                        help="development only: preserve and evaluate runs below 10 Hz")
    parser.add_argument("--validate-only", action="store_true",
                        help="validate and enumerate scenarios without creating results")
    args = parser.parse_args()
    if args.resume and args.validate_only:
        parser.error("--validate-only cannot be combined with --resume")
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    if args.resume and args.repetitions != 1:
        parser.error("--repetitions is fixed by a resumed suite manifest")
    if args.resume and args.allow_unqualified_vision:
        parser.error("vision qualification policy is fixed by a resumed suite manifest")
    if sum(value is not None for value in (args.suite, args.scenario, args.resume)) != 1:
        parser.error("choose exactly one of --suite, --scenario, or --resume")
    raise SystemExit(run_suite(args))


if __name__ == "__main__":
    main()
