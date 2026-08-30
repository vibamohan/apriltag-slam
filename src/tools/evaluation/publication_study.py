#!/usr/bin/env python3
"""Autonomously record, resume, audit, and report the frozen publication study."""

import argparse
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[3]
EVALUATION = ROOT / "src" / "tools" / "evaluation"
FAILURE_LOG = ROOT / "notes" / "gazebo-failure-log.md"

QUALIFICATION_ROUNDS = {
    1: {"calibration": -9000, "detection": -7000, "repair": -2000},
    2: {"calibration": 10000, "detection": 20000, "repair": 30000},
    # Declared after Q2 exposed infeasible connected-window repair regions.
    # Q3 is a disjoint remediation qualification block; Q2 remains immutable.
    3: {"calibration": 40000, "detection": 50000, "repair": 60000},
    # Q4 verifies the causal decision and conservative-threshold remediation
    # on seeds disjoint from every preceding qualification round.
    4: {"calibration": 70000, "detection": 80000, "repair": 90000},
    # Q5 validates the observability and absolute repair-safety remediation on
    # a fresh seed block; all earlier qualification evidence stays immutable.
    5: {"calibration": 100000, "detection": 110000, "repair": 120000},
    # Q6 validates the post-Q5 causal-state and qualification-semantics
    # remediation on another disjoint frozen block.
    6: {"calibration": 130000, "detection": 140000, "repair": 150000},
    # Q7 validates sustained-control calibration, early shared-pose fault
    # attribution, and explicit post-event visibility scans on fresh seeds.
    7: {"calibration": 160000, "detection": 170000, "repair": 180000},
    # Q8 validates measured co-visible neighbor attribution after Q7 showed
    # that pose-correction-derived synthetic neighbors suppress moved repair.
    8: {"calibration": 190000, "detection": 200000, "repair": 210000},
    # Q9 is declared before any Q9 recording. It validates the post-Q8
    # false-alarm remediation and independently test-split repair audit.
    9: {"calibration": 220000, "detection": 230000, "repair": 240000},
    # Q10 validates the post-Q9 physical-magnitude, guarded-reference, and
    # causal neighbor-separation remediation on a fresh frozen seed block.
    10: {"calibration": 250000, "detection": 260000, "repair": 270000},
    # Q11 is reserved before any recording for the post-Q10 distributed-fault,
    # candidate-selection, and recovery remediation. Its seed blocks are
    # disjoint from Q10 and every earlier formal qualification round.
    11: {"calibration": 280000, "detection": 290000, "repair": 300000},
    # Q11 was recorded before the focused v11 remediation passed. Q12 is
    # declared before any post-remediation formal recording and preserves Q11
    # as immutable failed evidence while using a fresh disjoint seed block.
    12: {"calibration": 310000, "detection": 320000, "repair": 330000},
}


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_model(root, model, source_manifest, revision):
    record = {"schema_version": 1, "model": str(model.resolve()),
              "model_sha256": sha256(model),
              "source_manifest_sha256": sha256(source_manifest),
              "git_revision": revision,
              "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    atomic_json(root / "frozen_model.json", record)
    return record


def command(*values, check=True, capture=False):
    return subprocess.run([sys.executable, *map(str, values)], cwd=ROOT, check=check,
                          text=True, capture_output=capture)


def git_metadata():
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                              text=True, capture_output=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, check=True,
                            text=True, capture_output=True).stdout.splitlines()
    dirty = any(not line.endswith(" notes/gazebo-failure-log.md") for line in status)
    return revision, dirty


def valid_trial(directory):
    metadata = directory / "trial.json"
    if not metadata.exists():
        return False
    try:
        value = json.loads(metadata.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return value.get("status") == "validated" and (directory / "bag" / "metadata.yaml").is_file()


def preserve_attempt(trial_dir, failed_root, attempt, reason):
    target = failed_root / trial_dir.name / f"attempt_{attempt:02d}"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"preserved attempt already exists: {target}")
    if trial_dir.exists():
        shutil.move(str(trial_dir), str(target))
    else:
        target.mkdir()
    atomic_json(target / "FAILED.json", {
        "reason": reason, "attempt": attempt,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
    return target


def jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def fmt(value):
    return "N/A" if value is None else f"`{value}`"


def append_gazebo_log(trial, artifact, result, reason=None, metrics=None, attempt=0):
    metrics = metrics or {}
    repair_rows = metrics.get("repair_rows", [])
    committed = sum(row.get("repair_committed") is True for row in repair_rows)
    rejected = sum(row.get("repair_committed") is False for row in repair_rows)
    proposals = len(repair_rows)
    health = metrics.get("health", {})
    timestamp = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    event = trial.get("event", {})
    success = result == "PASS"
    process_success = result != "FAIL"
    unavailable = ("the per-trial evaluator did not define this measurement" if process_success
                   else "the process failed before validated metrics were produced")
    text = f"""

---

## {timestamp} — {trial['id']} attempt {attempt}

Result: {result}

Artifacts: `{artifact}`

Configuration: `{trial['world']}`; scenario/failure `{trial.get('condition', event.get('label', 'static'))}`;
seed `{trial['seed']}`; duration `{metrics.get('duration', 'N/A')} s`;
trajectory `{trial.get('trajectory_config', 'trajectory_baseline.yaml')}`; mutation
`{'enabled' if trial.get('mutation_enabled') else 'disabled'}`.

Output summary

- Runs: `{'1/1' if process_success else '0/1'}` successful; failed-run count: `{0 if process_success else 1}`;
  process failure reason: {('N/A because recording and bag validation completed' if process_success else f'`{reason}`')}.
- Health: precision {fmt(health.get('precision'))}; recall {fmt(health.get('recall'))};
  F1 {fmt(health.get('f1'))}; false degradation {fmt(health.get('false_degradation'))}.
- Detection: rate {fmt(metrics.get('detection_rate'))}; latency {fmt(metrics.get('latency'))}.
- Landmark position RMSE: {fmt(metrics.get('translation_rmse'))}.
- Robot ATE/RMSE: {fmt(metrics.get('ate_rmse'))}.
- Repair: success {fmt(metrics.get('repair_success'))}; latency {fmt(metrics.get('repair_latency'))};
  proposals `{proposals}`; committed `{committed}`; rejected `{rejected}`.
- Recovery: before {fmt(metrics.get('recovery_before'))}; after {fmt(metrics.get('recovery_after'))};
  improvement {fmt(metrics.get('recovery_improvement'))}.

Observed failure

- {('No process failure; unavailable fields are N/A because ' + unavailable + '.' if success else reason)}
- Every repair N/A above is caused by {('no recorded proposal/commit in this trial' if success and not proposals else unavailable)}.

Meaning

- {('This is a validated trial artifact; scientific support is determined only by the frozen aggregate claim audit.' if success else 'The process completed but the measured limitation prevents this trial from being treated as passing evidence.' if process_success else 'This is an infrastructure or evaluator failure, not favorable or unfavorable algorithm evidence.')}

Next steps

1. {('Include this immutable trial in aggregate evaluation.' if success else 'Retry once with the identical seed and configuration while preserving this attempt.')}
2. Verification pass condition: validated bag duration and required topics, deterministic replay, and populated aggregate metrics without converting missing data to zero.
"""
    with FAILURE_LOG.open("a") as stream:
        stream.write(text)


def extract_trial(trial_dir, duration):
    if not (trial_dir / "features").exists():
        command(ROOT / "scripts" / "localization_tools.py", "datasets", "extract-features", trial_dir)
        command("-m", "localization_tools", "datasets", "replay-trial", trial_dir)
    feature = trial_dir / "features"
    decisions = feature / "decision_windows.jsonl"
    output = trial_dir / "publication_trial_metrics.json"
    command(EVALUATION / "evaluate.py", decisions, "--output", output,
            "--bootstrap-iterations", 0)
    metric = json.loads(output.read_text())
    trajectory_output = trial_dir / "publication_trajectory_metrics.json"
    command(EVALUATION / "evaluate.py", feature / "trajectory.jsonl", "--output",
            trajectory_output, "--bootstrap-iterations", 0)
    trajectory_metric = json.loads(trajectory_output.read_text())
    trajectory_rows = jsonl(feature / "trajectory.jsonl")
    phase_rmse = {}
    for phase in ("failure", "post_repair"):
        values = [row.get("trajectory_absolute_error") for row in trajectory_rows
                  if row.get("phase") == phase and row.get("trajectory_absolute_error") is not None]
        phase_rmse[phase] = ((sum(value * value for value in values) / len(values)) ** .5
                             if values else None)
    moved = metric.get("per_class", {}).get("moved", {})
    repairs = jsonl(feature / "repairs.jsonl")
    return {"duration": duration, "health": {"precision": moved.get("precision"),
            "recall": moved.get("recall"), "f1": moved.get("f1"),
            "false_degradation": None}, "detection_rate": metric.get("moved_recall"),
            "latency": metric.get("detection_latency_seconds_median"),
            "translation_rmse": metric.get("translation_rmse"),
            "ate_rmse": trajectory_metric.get("ate_rmse"), "repair_rows": repairs,
            "repair_success": (sum(r.get("repair_committed") is True for r in repairs) / len(repairs)
                               if repairs else None), "repair_latency": None,
            "recovery_before": phase_rmse["failure"],
            "recovery_after": phase_rmse["post_repair"],
            "recovery_improvement": ((phase_rmse["failure"] - phase_rmse["post_repair"]) /
                                     phase_rmse["failure"]
                                     if phase_rmse["failure"] not in (None, 0) and
                                     phase_rmse["post_repair"] is not None else None)}


class Study:
    def __init__(self, root, retries):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "study_state.json"
        self.state = (json.loads(self.state_path.read_text()) if self.state_path.exists() else
                      {"schema_version": 1, "trials": {}, "phases": {},
                       "created_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
        self.retries = retries

    def save(self):
        self.state["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        atomic_json(self.state_path, self.state)

    def record(self, manifest_path, output, model=None, dry_run=False):
        manifest = json.loads(manifest_path.read_text())
        output.mkdir(parents=True, exist_ok=True)
        if dry_run:
            arguments = [ROOT / "scripts" / "localization_tools.py", "datasets",
                         "run-trials", manifest_path, output, "--dry-run"]
            if model:
                arguments.extend(["--model-config", model])
            result = command(*arguments, capture=True)
            atomic_json(output / "dry_run_summary.json", {
                "manifest": str(manifest_path.resolve()),
                "manifest_sha256": sha256(manifest_path),
                "trial_count": len(manifest["trials"]),
                "commands_validated": len(result.stdout.splitlines()),
            })
            return []
        failed_root = output / ".failed_attempts"
        failures = []
        for trial in manifest["trials"]:
            trial_dir = output / trial["id"]
            # Offset pilot, calibration, qualification, diagnosis, and repair
            # manifests may intentionally reuse a human-readable trial ID.
            # Their retry/provenance histories must remain independent.
            state_key = f"{output.name}/{trial['id']}"
            entry = self.state["trials"].setdefault(state_key, {"attempts": []})
            preserved_trial_root = failed_root / trial["id"]
            if not entry["attempts"] and preserved_trial_root.exists():
                for preserved in sorted(preserved_trial_root.glob("attempt_*")):
                    try:
                        attempt_number = int(preserved.name.rsplit("_", 1)[1])
                    except (IndexError, ValueError):
                        continue
                    entry["attempts"].append({
                        "attempt": attempt_number, "returncode": None,
                        "wall_seconds": None, "timestamp_utc": None,
                        "migrated_from_preserved_artifact": str(preserved.resolve())})
                entry["attempts"].sort(key=lambda item: item["attempt"])
            if valid_trial(trial_dir):
                if entry.get("status") != "validated":
                    try:
                        trial_metrics = extract_trial(trial_dir, manifest["duration_seconds"])
                        append_gazebo_log(trial, trial_dir, "PASS", metrics=trial_metrics,
                                          attempt=entry.get("selected_attempt", 0))
                        entry.update(status="validated",
                                     trial_sha256=sha256(trial_dir / "trial.json"))
                    except Exception as error:
                        entry["status"] = "evaluation_failed"
                        entry["evaluation_error"] = str(error)
                        failures.append(trial["id"])
                self.save()
                continue
            # Resume after the last durably recorded attempt. Restarting at
            # zero collides with the append-only .failed_attempts directory
            # and can neither preserve nor retry an interrupted study cell.
            first_attempt = len(entry["attempts"])
            for attempt in range(first_attempt, self.retries + 1):
                started = time.monotonic()
                arguments = [ROOT / "scripts" / "localization_tools.py", "datasets",
                             "run-trials", manifest_path, output,
                             "--trial", trial["id"]]
                if model:
                    arguments.extend(["--model-config", model])
                result = command(*arguments, check=False, capture=True)
                record = {"attempt": attempt, "returncode": result.returncode,
                          "wall_seconds": time.monotonic() - started,
                          "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
                entry["attempts"].append(record)
                if result.returncode == 0 and valid_trial(trial_dir):
                    try:
                        trial_metrics = extract_trial(trial_dir, manifest["duration_seconds"])
                        append_gazebo_log(trial, trial_dir, "PASS", metrics=trial_metrics,
                                          attempt=attempt)
                        entry.update(status="validated", selected_attempt=attempt,
                                     trial_sha256=sha256(trial_dir / "trial.json"))
                    except Exception as error:
                        append_gazebo_log(trial, trial_dir, "PARTIAL", reason=str(error),
                                          metrics={"duration": manifest["duration_seconds"]},
                                          attempt=attempt)
                        entry.update(status="evaluation_failed", selected_attempt=attempt,
                                     evaluation_error=str(error))
                        failures.append(trial["id"])
                    self.save()
                    break
                reason = (result.stderr or result.stdout or
                          f"trial process returned {result.returncode}").strip()[-2000:]
                preserved = preserve_attempt(trial_dir, failed_root, attempt, reason)
                append_gazebo_log(trial, preserved, "FAIL", reason=reason,
                                  metrics={"duration": manifest["duration_seconds"]},
                                  attempt=attempt)
                self.save()
            else:
                entry["status"] = "persistent_failure"
                failures.append(trial["id"])
                self.save()
        return failures


def subset_manifest(source, target, predicate, seed_offset=None):
    value = json.loads(source.read_text())
    trials = []
    for trial in value["trials"]:
        if predicate(trial):
            trial = dict(trial)
            if seed_offset is not None:
                trial["seed"] += seed_offset
                trial["id"] = "pilot_" + trial["id"]
            trials.append(trial)
    value["name"] = target.stem
    value["trials"] = trials
    atomic_json(target, value)


def qualification_manifest(source, target, *, repetitions, seed_offset,
                           repair=False, evaluation_split="train"):
    """Create a disjoint development manifest independent of formal repeats.

    The source manifest may contain only one formal repetition.  Qualification
    must still contain its preregistered number of seeds and must exercise only
    the deployed proposed method, never comparator strategies that happen to
    share the ``proposed`` ablation label.
    """
    value = json.loads(source.read_text())
    bases = {}
    for trial in value["trials"]:
        if (trial.get("split") != "train" or trial.get("ablation") != "proposed" or
                trial.get("observation_robust_model", "least_squares") != "least_squares"):
            continue
        if repair and (trial.get("repair_strategy") != "new_landmark_epoch" or
                       trial.get("repair_region_policy") != "observation_induced"):
            continue
        key = (trial["world"], trial["condition"])
        bases.setdefault(key, trial)
    trials = []
    for base_index, (_, base) in enumerate(sorted(bases.items())):
        for repetition in range(repetitions):
            trial = dict(base)
            trial["split"] = evaluation_split
            trial["seed"] = int(base["seed"]) + seed_offset + repetition
            trial["id"] = (f"{target.stem}_{base_index:02d}_"
                           f"{base['world'].removesuffix('_world')}_"
                           f"{base['condition']}_{repetition:02d}")
            trials.append(trial)
    if not trials:
        raise ValueError(f"qualification manifest would be empty: {target}")
    value["name"] = target.stem
    value["trials"] = trials
    value["qualification_protocol"] = {
        "source_manifest_sha256": sha256(source),
        "development_only": True,
        "repetitions_per_world_condition": repetitions,
        "seed_offset": seed_offset,
        "deployed_method_only": True,
        "evaluation_split": evaluation_split,
    }
    atomic_json(target, value)


def write_qualification_report(root, revision, qualification_round=1):
    audit_paths = {
        "detection": root / "detection_qualification_artifacts" /
                     "detection_qualification_audit.json",
        "repair": root / "repair_qualification_artifacts" /
                  "repair_qualification_audit.json",
    }
    audits = {name: json.loads(path.read_text()) for name, path in audit_paths.items()
              if path.exists()}
    state_path = root / "study_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    execution_failures = {}
    for name in audit_paths:
        prefix = f"{name}_qualification/"
        failed_trials = [trial for trial, item in state.get("trials", {}).items()
                         if trial.startswith(prefix) and
                         item.get("status") == "persistent_failure"]
        execution_failures[name] = {
            "persistent_failure_count": len(failed_trials),
            "trials": sorted(failed_trials),
        }
    failed = {name: [gate for gate, passed in audit.get("gates", {}).items() if not passed]
              for name, audit in audits.items()}
    manifests = {}
    for name in ("calibration_pilot", "detection_qualification", "repair_qualification"):
        path = root / "manifests" / f"{name}.json"
        if path.exists():
            manifests[name] = {
                "path": str(path.resolve()), "sha256": sha256(path),
                "trial_count": len(json.loads(path.read_text())["trials"])}
    model = root / "calibration_artifacts" / "calibrated_models.yaml"
    learned_manifest = root / "frozen_models" / "model_manifest.json"
    report = {
        "schema_version": 1,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_revision": revision,
        "qualification_round": qualification_round,
        "manifests": manifests,
        "calibrated_model": ({"path": str(model.resolve()), "sha256": sha256(model)}
                             if model.exists() else None),
        "learned_model_bundle": ({"path": str(learned_manifest.resolve()),
                                  "sha256": sha256(learned_manifest)}
                                 if learned_manifest.exists() else None),
        "audits": audits,
        "execution_failures": execution_failures,
        "failed_gates": failed,
        "ready_to_begin_manuscript": (
            set(audits) == set(audit_paths) and all(audit.get("passed") for audit in audits.values())),
        "reproduction_commands": [
            f"python3 src/tools/evaluation/publication_study.py {root} --phase calibration "
            f"--qualification-round {qualification_round}",
            f"python3 src/tools/evaluation/publication_study.py {root} "
            f"--phase detection_qualification --qualification-round {qualification_round}",
            f"python3 src/tools/evaluation/publication_study.py {root} "
            f"--phase repair_qualification --qualification-round {qualification_round}",
        ],
    }
    atomic_json(root / "qualification_report.json", report)
    lines = ["# Manuscript-readiness qualification", "",
             f"Revision: `{revision}`", "",
             f"Qualification round: `Q{qualification_round}`", "",
             ("Result: **PASS**" if report["ready_to_begin_manuscript"] else
              "Result: **NOT READY**"), ""]
    for name in ("detection", "repair"):
        audit = audits.get(name)
        if audit is None:
            count = execution_failures[name]["persistent_failure_count"]
            if count:
                lines.append(
                    f"- {name}: FAIL — {count} persistent trial failures; "
                    "no aggregate metric audit was possible")
            else:
                lines.append(f"- {name}: N/A — qualification has not completed")
        elif audit["passed"]:
            lines.append(f"- {name}: PASS")
        else:
            lines.append(f"- {name}: FAIL — {', '.join(failed[name])}")
    lines.extend(["", "Exact metrics, hashes, artifact paths, and reproduction commands are in "
                  "`qualification_report.json`.", ""])
    (root / "qualification_report.md").write_text("\n".join(lines))
    return report


def ensure_manifests(directory, repetitions, comparators):
    directory.mkdir(parents=True, exist_ok=True)
    diagnosis = directory / "diagnosis.json"
    repair = directory / "repair.json"
    if not diagnosis.exists():
        command("-m", "localization_tools", "datasets", "generate-study-manifest",
                "diagnosis", diagnosis, "--repetitions", repetitions,
                "--comparator-repetitions", comparators)
    if not repair.exists():
        command("-m", "localization_tools", "datasets", "generate-study-manifest",
                "repair", repair, "--repetitions", repetitions,
                "--comparator-repetitions", comparators)
    for path in (diagnosis, repair):
        protocol = json.loads(path.read_text()).get("protocol", {})
        if (protocol.get("primary_repetitions") != repetitions or
                protocol.get("comparator_repetitions") != comparators):
            raise RuntimeError(
                f"existing frozen manifest repetition counts do not match request: {path}")
    return diagnosis, repair


def evaluate_qualification(artifacts, kind):
    qualification_split = "test"
    proposed_decisions = artifacts / f"{qualification_split}_decision_windows_proposed.jsonl"
    decisions = (proposed_decisions if proposed_decisions.exists()
                 else artifacts / f"{qualification_split}_decision_windows.jsonl")
    repairs = artifacts / f"{qualification_split}_repairs.jsonl"
    if kind == "detection":
        output = artifacts / "qualification_detection_metrics.json"
        command(EVALUATION / "evaluate.py", decisions, "--output", output,
                "--bootstrap-iterations", 1000)
        metric = json.loads(output.read_text())
        decision_rows = jsonl(decisions)
        healthy = [row for row in decision_rows if row.get("truth") == "healthy"]
        healthy_false_moved = (sum(row.get("prediction") == "moved" for row in healthy) /
                               len(healthy) if healthy else None)
        event_detection = metric.get("per_class_event_detection", {})
        gates = {
            "moved_recall": metric.get("moved_recall") is not None and
                            metric["moved_recall"] >= .80,
            "false_alarms": metric.get("false_moved_alarms_per_simulated_hour") is not None and
                            metric["false_moved_alarms_per_simulated_hour"] <= 1.,
            "latency": metric.get("detection_revisits_median") is not None and
                       metric["detection_revisits_median"] <= 2.,
            "healthy_anchor_false_moved": healthy_false_moved is not None and
                                          healthy_false_moved <= .05,
            "occluded_or_degraded_event_detection":
                event_detection.get("occluded_or_degraded", {}).get("detection_rate") == 1.0,
            "missing_event_detection":
                event_detection.get("missing", {}).get("detection_rate") == 1.0,
            "robot_fault_event_detection":
                event_detection.get("robot_fault", {}).get("detection_rate") == 1.0,
            "event_coverage": metric.get("event_coverage_rate") == 1.0}
        audit = {"kind": kind, "qualification_split": qualification_split,
                 "input_path": str(decisions.resolve()), "metrics": metric,
                 "healthy_anchor_false_moved_rate": healthy_false_moved,
                 "gates": gates, "passed": all(gates.values())}
    else:
        output = artifacts / "qualification_repair_metrics.json"
        command(EVALUATION / "evaluate.py", repairs, "--output", output,
                "--bootstrap-iterations", 1000)
        metric = json.loads(output.read_text())
        gates = {
            "moved_repair_success": metric.get("moved_repair_success_rate") is not None and
                                    metric["moved_repair_success_rate"] >= .80,
            "zero_false_repairs": metric.get("false_repair_rate") == 0.,
            "held_out_improvement": metric.get("held_out_relative_reduction_mean") is not None and
                                    metric["held_out_relative_reduction_mean"] >= .10,
            "position_accuracy": metric.get("position_error_after_max") is not None and
                                 metric["position_error_after_max"] < .10,
            "absolute_accuracy_nonworsening":
                metric.get("absolute_accuracy_nonworsening_rate") == 1.0,
            "positive_recovery": metric.get("positive_recovery_rate") == 1.0}
        gates["eligible_repair_rows"] = bool(jsonl(repairs))
        audit = {"kind": kind, "qualification_split": qualification_split,
                 "input_path": str(repairs.resolve()), "metrics": metric, "gates": gates,
                 "passed": all(gates.values())}
    atomic_json(artifacts / f"{kind}_qualification_audit.json", audit)
    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="immutable publication-study output root")
    parser.add_argument("--phase", choices=("preflight", "pilot", "calibration",
                                             "detection_qualification", "diagnosis",
                                             "repair_qualification", "repair", "manuscript",
                                             "archive", "qualification", "all"), default="all")
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--comparator-repetitions", type=int, default=5)
    parser.add_argument("--max-infrastructure-retries", type=int, default=1)
    parser.add_argument("--qualification-round", type=int, choices=tuple(QUALIFICATION_ROUNDS),
                        default=1, help="predeclared disjoint development seed block")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="permitted only for nonformal dry runs and pilots")
    parser.add_argument("--readiness-audit", type=Path,
                        help="required passing focused-remediation audit before post-Q10 recording")
    args = parser.parse_args()
    if args.qualification_round >= 11 and not args.dry_run and args.phase != "preflight":
        if args.readiness_audit is None or not args.readiness_audit.is_file():
            raise RuntimeError(
                f"Q{args.qualification_round} requires --readiness-audit from fresh focused "
                "validation")
        readiness = json.loads(args.readiness_audit.read_text())
        source_report = Path(readiness.get("source_report", ""))
        source_hash = readiness.get("source_report_sha256")
        if (readiness.get("passed") is not True or
                readiness.get("evidence_complete") is not True or
                not source_report.is_file() or not source_hash or
                sha256(source_report) != source_hash or
                json.loads(source_report.read_text()).get("evidence_complete") is not True):
            raise RuntimeError(
                f"Q{args.qualification_round} focused-remediation readiness audit did not pass")
    revision, dirty = git_metadata()
    formal = args.phase in {"calibration", "detection_qualification",
                            "repair_qualification", "qualification", "diagnosis",
                            "repair", "all"} and not args.dry_run
    if formal and dirty and not args.allow_dirty:
        raise RuntimeError("formal recording requires a clean Git worktree")
    args.root.mkdir(parents=True, exist_ok=True)
    lock = (args.root / ".study.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    diagnosis, repair = ensure_manifests(
        args.root / "manifests", args.repetitions, args.comparator_repetitions)
    study = Study(args.root, args.max_infrastructure_retries)
    offsets = QUALIFICATION_ROUNDS[args.qualification_round]
    prior_round = study.state.get("qualification_round")
    if prior_round is not None and prior_round != args.qualification_round:
        raise RuntimeError(
            f"study root is already bound to qualification round {prior_round}; "
            "use a fresh output root for a different round")
    study.state.update(git_revision=revision, formal_worktree_dirty=dirty,
                       qualification_round=args.qualification_round,
                       manifest_sha256={"diagnosis": sha256(diagnosis), "repair": sha256(repair)})
    study.save()
    phases = (["preflight", "pilot", "calibration", "detection_qualification",
               "diagnosis", "repair_qualification", "repair", "manuscript", "archive"]
              if args.phase == "all" else
              ["calibration", "detection_qualification", "repair_qualification"]
              if args.phase == "qualification" else [args.phase])
    if not args.dry_run and any(phase in {"pilot", "calibration", "detection_qualification",
                                         "diagnosis", "repair_qualification", "repair"}
                                for phase in phases):
        package = subprocess.run(["ros2", "pkg", "prefix", "robot_bringup"], cwd=ROOT,
                                 text=True, capture_output=True)
        if package.returncode != 0:
            raise RuntimeError("robot_bringup is not discoverable; source install/setup.bash "
                               "before recording any Gazebo trial")
    for phase in phases:
        if phase == "preflight":
            if not args.dry_run:
                subprocess.run([str(ROOT / "scripts" / "workspace.bash"), "build"],
                               cwd=ROOT, check=True)
                subprocess.run([str(ROOT / "scripts" / "workspace.bash"), "test"],
                               cwd=ROOT, check=True)
            study.record(diagnosis, args.root / "dry_run", dry_run=True)
        elif phase == "pilot":
            pilot = args.root / "manifests" / "timing_pilot.json"
            subset_manifest(diagnosis, pilot,
                            lambda trial: trial["ablation"] == "proposed" and
                            int(trial["id"].rsplit("_", 1)[1]) == 0,
                            seed_offset=-5000)
            value = json.loads(pilot.read_text())
            value["trials"] = value["trials"][:20]
            atomic_json(pilot, value)
            failures = study.record(pilot, args.root / "timing_pilot", dry_run=args.dry_run)
            if not args.dry_run:
                successful_wall_seconds = []
                for trial in value["trials"]:
                    entry = study.state["trials"].get(
                        f"timing_pilot/{trial['id']}",
                        study.state["trials"].get(trial["id"], {}))
                    if entry.get("status") != "validated":
                        continue
                    selected = entry.get("selected_attempt")
                    attempt = next((item for item in entry.get("attempts", [])
                                    if item.get("attempt") == selected), None)
                    if attempt is not None:
                        successful_wall_seconds.append(float(attempt["wall_seconds"]))
                required_valid = max(1, int(.8 * len(value["trials"])))
                total_trials = (len(json.loads(diagnosis.read_text())["trials"]) +
                                len(json.loads(repair.read_text())["trials"]))
                projected = ((sum(successful_wall_seconds) /
                              len(successful_wall_seconds)) * total_trials
                             if successful_wall_seconds else None)
                study.state["pilot_validated_count"] = len(successful_wall_seconds)
                study.state["pilot_required_valid_count"] = required_valid
                study.state["projected_wall_hours"] = (
                    projected / 3600. if projected is not None else None)
                study.state["resource_gate_passed"] = (
                    len(successful_wall_seconds) >= required_valid and
                    projected is not None and projected <= 96 * 3600)
        elif phase == "calibration":
            pilot = args.root / "manifests" / "calibration_pilot.json"
            qualification_manifest(diagnosis, pilot, repetitions=3,
                                   seed_offset=offsets["calibration"])
            failures = study.record(pilot, args.root / "calibration_pilot",
                                    dry_run=args.dry_run)
            if not failures and not args.dry_run:
                command(EVALUATION / "run_study.py", pilot,
                        args.root / "calibration_pilot", args.root / "calibration_artifacts",
                        "--skip-recording")
                study.state["preliminary_model_sha256"] = sha256(
                    args.root / "calibration_artifacts" / "calibrated_models.yaml")
        elif phase == "detection_qualification":
            model = args.root / "calibration_artifacts" / "calibrated_models.yaml"
            if not args.dry_run and not model.exists():
                raise FileNotFoundError("calibration fitting must finish before qualification")
            qualification = args.root / "manifests" / "detection_qualification.json"
            qualification_manifest(diagnosis, qualification, repetitions=2,
                                   seed_offset=offsets["detection"], evaluation_split="test")
            failures = study.record(qualification, args.root / "detection_qualification",
                                    model=model, dry_run=args.dry_run)
            if not failures and not args.dry_run:
                artifacts = args.root / "detection_qualification_artifacts"
                command(EVALUATION / "run_study.py", qualification,
                        args.root / "detection_qualification", artifacts,
                        "--skip-recording", "--model-config", model)
                audit = evaluate_qualification(artifacts, "detection")
                study.state["detection_qualification_passed"] = audit["passed"]
            if not args.dry_run:
                study.state["detection_qualification_passed"] = (
                    not failures and audit["passed"])
                write_qualification_report(args.root, revision, args.qualification_round)
        elif phase == "diagnosis":
            qualification_audit = (args.root / "detection_qualification_artifacts" /
                                   "detection_qualification_audit.json")
            if not args.dry_run and (not qualification_audit.exists() or
                    not json.loads(qualification_audit.read_text()).get("passed")):
                raise RuntimeError("formal diagnosis is blocked by detection qualification")
            failures = study.record(diagnosis, args.root / "diagnosis", dry_run=args.dry_run)
            if failures:
                study.state["submission_ready"] = False
            elif not args.dry_run:
                command(EVALUATION / "run_study.py", diagnosis, args.root / "diagnosis",
                        args.root / "diagnosis_artifacts", "--skip-recording")
                frozen = freeze_model(args.root,
                    args.root / "diagnosis_artifacts" / "calibrated_models.yaml",
                    diagnosis, revision)
                study.state["frozen_model"] = frozen
        elif phase == "repair_qualification":
            model = args.root / "calibration_artifacts" / "calibrated_models.yaml"
            if not args.dry_run and not model.exists():
                raise FileNotFoundError(
                    "calibration fitting must finish before repair qualification")
            qualification = args.root / "manifests" / "repair_qualification.json"
            qualification_manifest(repair, qualification, repetitions=3,
                                   seed_offset=offsets["repair"], repair=True,
                                   evaluation_split="test")
            failures = study.record(qualification, args.root / "repair_qualification",
                                    model=model, dry_run=args.dry_run)
            if not failures and not args.dry_run:
                artifacts = args.root / "repair_qualification_artifacts"
                command(EVALUATION / "run_study.py", qualification,
                        args.root / "repair_qualification", artifacts,
                        "--skip-recording", "--model-config", model)
                audit = evaluate_qualification(artifacts, "repair")
                study.state["repair_qualification_passed"] = audit["passed"]
            if not args.dry_run:
                study.state["repair_qualification_passed"] = (
                    not failures and audit["passed"])
                write_qualification_report(args.root, revision, args.qualification_round)
        elif phase == "repair":
            model = args.root / "diagnosis_artifacts" / "calibrated_models.yaml"
            if not args.dry_run and not model.exists():
                raise FileNotFoundError("diagnosis calibration must be frozen before repair")
            frozen_record = args.root / "frozen_model.json"
            if not args.dry_run and (not frozen_record.exists() or
                    json.loads(frozen_record.read_text()).get("model_sha256") != sha256(model)):
                raise RuntimeError("repair model does not match the frozen model record")
            qualification_audit = (args.root / "repair_qualification_artifacts" /
                                   "repair_qualification_audit.json")
            if not args.dry_run and (not qualification_audit.exists() or
                    not json.loads(qualification_audit.read_text()).get("passed")):
                raise RuntimeError("formal repair is blocked by repair qualification")
            failures = study.record(repair, args.root / "repair", model=model,
                                    dry_run=args.dry_run)
            if failures:
                study.state["submission_ready"] = False
            elif not args.dry_run:
                command(EVALUATION / "run_study.py", repair, args.root / "repair",
                        args.root / "repair_artifacts", "--skip-recording",
                        "--model-config", model)
        elif phase == "manuscript":
            command(EVALUATION / "generate_manuscript.py", args.root)
        elif phase == "archive":
            if not args.dry_run:
                command(EVALUATION / "study_archive.py", args.root)
        study.state["phases"][phase] = {"completed_utc":
            dt.datetime.now(dt.timezone.utc).isoformat(), "dry_run": args.dry_run}
        study.save()


if __name__ == "__main__":
    main()
