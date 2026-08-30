import importlib
import importlib.util
import json
import jsonschema
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def module(name, relative):
    if relative == "localization_tools/datasets.py":
        return importlib.import_module("localization_tools.datasets")
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_preserved_attempt_is_append_only_and_keeps_failure_reason(tmp_path):
    study = module("publication_study", "src/tools/evaluation/publication_study.py")
    trial = tmp_path / "results" / "trial-a"
    trial.mkdir(parents=True)
    (trial / "partial.log").write_text("evidence")
    target = study.preserve_attempt(trial, tmp_path / "results" / ".failed_attempts",
                                    0, "transport failed")
    assert not trial.exists()
    assert (target / "partial.log").read_text() == "evidence"
    assert json.loads((target / "FAILED.json").read_text())["reason"] == "transport failed"


def test_generated_publication_manifest_satisfies_runner_schema():
    generator = module("publication_manifest", "localization_tools/datasets.py")
    schema = json.loads((ROOT / "src/tools/datasets/scenarios/trial.schema.json").read_text())
    jsonschema.validate(generator.generate("diagnosis", 20, 10), schema)
    repair = generator.generate("repair", 20, 10)
    jsonschema.validate(repair, schema)
    static = next(trial for trial in repair["trials"]
                  if trial["world"] == "static_world" and
                  trial["condition"] == "translated_20cm")
    assert repair["duration_seconds"] == 40.
    assert static["trajectory_config"] == "trajectory_static_repair.yaml"
    assert static["event"]["time_seconds"] == 22.
    diagnosis = generator.generate("diagnosis", 20, 10)
    expected_trajectories = {
        "static_world": "trajectory_static_repair.yaml",
        "corridor_world": "trajectory_corridor_repair.yaml",
        "cluttered_office_world": "trajectory_cluttered_office.yaml",
        "open_room_world": "trajectory_open_room_repair.yaml",
    }
    assert all(trial["trajectory_config"] == expected_trajectories[trial["world"]]
               for trial in diagnosis["trials"])
    corridor_translations = [trial for trial in repair["trials"]
                             if trial["world"] == "corridor_world" and
                             trial["condition"].startswith("translated_")]
    assert corridor_translations
    assert all(trial["event"]["new_pose_xyz_rpy"][1] == 2.4
               and trial["event"]["new_pose_xyz_rpy"][0] > 2.0
               for trial in corridor_translations)
    methods = {(trial["repair_strategy"], trial["repair_region_policy"])
               for trial in repair["trials"]}
    assert methods == {
        ("new_landmark_epoch", "connected_poses"),
        ("new_landmark_epoch", "temporal_window"),
        ("new_landmark_epoch", "observation_induced"),
        ("global_epoch_optimization", "global_graph"),
        ("overwrite", "global_graph"),
        ("discard_remap", "global_graph")}


def test_conference_freeze_manifest_has_paired_comparator_seeds():
    generator = module("publication_manifest", "localization_tools/datasets.py")
    repair = generator.generate("repair", 10, 5)
    group = [trial for trial in repair["trials"]
             if trial["world"] == "static_world" and
             trial["condition"] == "rotated_30deg"]
    by_method = {}
    for trial in group:
        method = (trial["repair_strategy"], trial["repair_region_policy"])
        by_method.setdefault(method, set()).add(trial["seed"])
    proposed = by_method[("new_landmark_epoch", "observation_induced")]
    for method, seeds in by_method.items():
        if method != ("new_landmark_epoch", "observation_induced"):
            assert len(seeds) == 5
            assert seeds <= proposed


def test_publication_launcher_sources_built_workspace():
    launcher = (ROOT / "scripts/run_publication_study.sh").read_text()
    assert 'source "$repo_root/install/setup.bash"' in launcher
    assert 'source /opt/ros/lyrical/setup.bash' in launcher


def test_manuscript_generator_uses_conference_mode_and_frozen_seed_counts(tmp_path):
    manuscript = module("conference_manuscript",
                        "src/tools/evaluation/generate_manuscript.py")
    source = manuscript.manuscript_text({"claim_support": {}})
    assert r"\documentclass[conference]{IEEEtran}" in source
    assert "least-squares cells use 10 seeds" in source
    assert "paired diagnosis and repair comparators use" in source
    manuscript.write_class_table(tmp_path / "classes.tex", {
        "per_class_event_detection": {
            "robot_fault": {"detected_count": 4, "event_count": 5,
                            "detection_rate": .8}}})
    assert "robot\\_fault & 4 / 5 & 0.800" in (tmp_path / "classes.tex").read_text()


def test_study_archive_detects_changed_payload(tmp_path):
    archive = module("study_archive", "src/tools/evaluation/study_archive.py")
    trial = tmp_path / "diagnosis" / "trial-a"
    bag = trial / "bag"
    bag.mkdir(parents=True)
    payload = bag / "trial.mcap"
    payload.write_bytes(b"immutable")
    (trial / "trial.json").write_text(json.dumps({
        "status": "validated",
        "bag_files_sha256": {"bag/trial.mcap": archive.digest(payload)}}))
    archive.validate_trials(tmp_path)
    before = archive.inventory(tmp_path)
    payload.write_bytes(b"changed")
    assert archive.inventory(tmp_path) != before


def test_trial_provenance_separates_mandatory_log_from_code_dirtiness():
    source = (ROOT / "localization_tools/run_trials.py").read_text()
    assert 'gazebo_failure_log_sha256_at_start' in source
    assert 'notes/gazebo-failure-log.md' in source


def test_cluster_bootstrap_and_repair_gates_use_trial_level_evidence():
    evaluation = module("publication_evaluate", "src/tools/evaluation/evaluate.py")
    rows = []
    for trial, before, after in (("a", 10., 7.), ("b", 20., 12.)):
        for observation in range(20):
            rows.append({"trial_id": trial, "run_id": trial, "truth": "moved",
                         "prediction": "moved", "probabilities": {"moved": .9},
                         "repair_committed": observation == 0,
                         "held_out_pixel_rmse_before": before,
                         "held_out_pixel_rmse_after": after,
                         "localized_factor_count": 10, "global_factor_count": 100,
                         "local_to_global_error_ratio": 1.01,
                         "local_to_global_runtime_ratio": .2})
    result = evaluation.evaluate(rows, bootstrap_iterations=100, seed=7)
    assert result["held_out_relative_reduction_mean"] == .35
    interval = result["confidence_intervals"]["held_out_relative_reduction_mean"]
    assert interval["lower_95"] >= .3
    assert interval["upper_95"] <= .4


def test_manuscript_is_bound_to_claim_audit(tmp_path):
    generator = module("generate_manuscript", "src/tools/evaluation/generate_manuscript.py")
    diagnosis = {"moved_average_precision": .92,
                 "false_moved_alarms_per_simulated_hour": .2,
                 "detection_revisits_median": 1}
    repair = {"held_out_pixel_rmse_before_mean": 4.,
              "held_out_pixel_rmse_after_mean": 2., "localized_graph_fraction_mean": .1,
              "local_to_global_error_ratio_mean": 1.01,
              "local_to_global_runtime_ratio_mean": .3, "false_repair_rate": 0.}
    audit = {"claim_support": {"h1": True, "h2": True, "h3": False,
                                "safety": True}}
    trajectory = {"ate_rmse": .04, "recovery_improvement": .3}
    for directory, name, value in (
            ("diagnosis_artifacts", "test_diagnosis_metrics.json", diagnosis),
            ("repair_artifacts", "test_repair_metrics.json", repair),
            ("repair_artifacts", "test_trajectory_metrics.json", trajectory),
            ("repair_artifacts", "claim_audit.json", audit)):
        path = tmp_path / directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    old = __import__("sys").argv
    try:
        __import__("sys").argv = ["generate_manuscript.py", str(tmp_path)]
        generator.main()
    finally:
        __import__("sys").argv = old
    manuscript = (tmp_path / "manuscript" / "main.tex").read_text()
    claims = (tmp_path / "manuscript" / "generated" / "claim_table.tex").read_text()
    assert "The frozen evaluation supports H1, H2" in manuscript
    assert "H3 & error, factors, runtime & Not supported" in claims
    assert (tmp_path / "manuscript" / "check_manuscript.py").exists()


def test_phase_trajectory_metrics_report_recovery_without_inventing_missing_data(tmp_path):
    study = module("study_metrics", "src/tools/evaluation/run_study.py")
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"ate_rmse": .2}))
    rows = [{"phase": "failure", "trajectory_absolute_error": .4},
            {"phase": "failure", "trajectory_absolute_error": .2},
            {"phase": "post_repair", "trajectory_absolute_error": .1}]
    study.add_phase_metrics(path, rows)
    result = json.loads(path.read_text())
    assert result["phase_ate_rmse"]["failure"] > result["phase_ate_rmse"]["post_repair"]
    assert result["recovery_improvement"] > 0


def test_trajectory_diagnosis_uses_calibrated_affected_landmark_without_truth_leakage():
    study = module("study_trajectory_diagnosis", "src/tools/evaluation/run_study.py")
    trajectories = [
        {"trial_id": "moved", "timestamp": 5.0, "truth": "moved",
         "affected_landmark_id": 7},
        {"trial_id": "moved", "timestamp": 5.5, "truth": "healthy",
         "affected_landmark_id": 7},
    ]
    decisions = [
        {"trial_id": "moved", "timestamp": 5.0, "landmark_id": 7,
         "prediction": "moved", "probabilities": {"moved": .8, "healthy": .2}},
        {"trial_id": "moved", "timestamp": 5.0, "landmark_id": 8,
         "prediction": "robot_fault",
         "probabilities": {"robot_fault": .99, "healthy": .01}},
        {"trial_id": "moved", "timestamp": 5.5, "landmark_id": 7,
         "prediction": "healthy", "probabilities": {"healthy": .9, "moved": .1}},
    ]
    result = study.annotate_trajectory_diagnosis(trajectories, decisions)
    assert [row["prediction"] for row in result] == ["moved", "healthy"]


def test_trajectory_diagnosis_surfaces_global_nonhealthy_alarm_and_missing_alignment():
    study = module("study_global_trajectory_diagnosis", "src/tools/evaluation/run_study.py")
    trajectories = [
        {"trial_id": "fault", "timestamp": 2.0, "truth": "robot_fault",
         "affected_landmark_id": None},
        {"trial_id": "fault", "timestamp": 4.0, "truth": "healthy",
         "affected_landmark_id": None},
    ]
    decisions = [
        {"trial_id": "fault", "timestamp": 2.0, "landmark_id": 1,
         "prediction": "healthy", "probabilities": {"healthy": .99}},
        {"trial_id": "fault", "timestamp": 2.0, "landmark_id": 2,
         "prediction": "robot_fault", "probabilities": {"robot_fault": .7}},
    ]
    result = study.annotate_trajectory_diagnosis(trajectories, decisions)
    assert result[0]["prediction"] == "robot_fault"
    assert result[1]["prediction"] is None


def test_repair_outcomes_join_absolute_accuracy_and_recovery():
    study = module("study_outcomes", "src/tools/evaluation/run_study.py")
    repairs = [{"timestamp": 5., "repair_committed": True, "affected_state_ids": [0]}]
    decisions = [
        {"timestamp": 4., "landmark_id": 0, "translation_error": .2},
        {"timestamp": 6., "landmark_id": 0, "translation_error": .08}]
    trajectory = [
        {"phase": "failure", "trajectory_absolute_error": .2},
        {"phase": "post_repair", "trajectory_absolute_error": .1}]
    result = study.annotate_repair_outcomes(repairs, decisions, trajectory)[0]
    assert result["position_error_before"] == .2
    assert result["position_error_after"] == .08
    assert result["recovery_improvement"] == .5


def test_repair_outcomes_use_equal_adjacent_recovery_windows_and_rotation_axis():
    study = module("study_matched_outcomes", "src/tools/evaluation/run_study.py")
    repairs = [{"timestamp": 5., "repair_committed": True, "affected_state_ids": [0],
                "condition": "rotated_30deg"}]
    decisions = [
        {"timestamp": 4., "landmark_id": 0, "translation_error": .002,
         "rotation_error": .5},
        {"timestamp": 6., "landmark_id": 0, "translation_error": .02,
         "rotation_error": .04},
    ]
    trajectory = ([{"phase": "failure", "trajectory_absolute_error": value}
                   for value in (1., 1., 1., .4, .4)] +
                  [{"phase": "post_repair", "trajectory_absolute_error": value}
                   for value in (.2, .2)])
    result = study.annotate_repair_outcomes(repairs, decisions, trajectory)[0]
    assert result["primary_accuracy_error"] == "rotation"
    assert result["primary_error_before"] == .5
    assert result["primary_error_after"] == .04
    assert result["recovery_sample_count"] == 2
    assert result["recovery_before"] == .4
    assert result["recovery_after"] == .2


def test_repair_qualification_requires_accuracy_and_positive_recovery(tmp_path):
    controller = module("qualification_controller", "src/tools/evaluation/publication_study.py")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    rows = [{"trial_id": "moved", "run_id": "moved", "truth": "moved",
             "repair_committed": True, "held_out_pixel_rmse_before": 10.,
             "held_out_pixel_rmse_after": 5., "position_error_before": .12,
             "position_error_after": .08,
             "recovery_improvement": .2},
            {"trial_id": "control", "run_id": "control", "truth": "healthy",
             "repair_committed": False}]
    (artifacts / "test_repairs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows))
    (artifacts / "test_decision_windows.jsonl").write_text("")
    audit = controller.evaluate_qualification(artifacts, "repair")
    assert audit["passed"]
    assert audit["qualification_split"] == "test"
    assert audit["input_path"].endswith("test_repairs.jsonl")
    rows[0]["position_error_after"] = .11
    (artifacts / "test_repairs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows))
    audit = controller.evaluate_qualification(artifacts, "repair")
    assert not audit["passed"]
    assert not audit["gates"]["position_accuracy"]
    rows[0]["position_error_after"] = .09
    rows[0]["position_error_before"] = .08
    (artifacts / "test_repairs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows))
    audit = controller.evaluate_qualification(artifacts, "repair")
    assert not audit["passed"]
    assert not audit["gates"]["absolute_accuracy_nonworsening"]


def test_repair_qualification_requires_eighty_percent_success(tmp_path):
    controller = module("qualification_success_gate", "src/tools/evaluation/publication_study.py")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    rows = []
    for index in range(5):
        committed = index < 3
        rows.append({
            "trial_id": f"moved-{index}", "truth": "moved",
            "repair_committed": committed,
            "outcome": "committed" if committed else "rejected",
            **({"held_out_pixel_rmse_before": 2.0,
                "held_out_pixel_rmse_after": 1.0,
                "position_error_before": .08, "position_error_after": .04,
                "recovery_improvement": .2} if committed else {})})
    (artifacts / "test_repairs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows))
    audit = controller.evaluate_qualification(artifacts, "repair")
    assert not audit["passed"]
    assert not audit["gates"]["moved_repair_success"]


def test_repair_qualification_rejects_empty_test_evidence(tmp_path):
    controller = module("qualification_empty_repair_gate",
                        "src/tools/evaluation/publication_study.py")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "test_repairs.jsonl").write_text("")
    audit = controller.evaluate_qualification(artifacts, "repair")
    assert not audit["passed"]
    assert not audit["gates"]["eligible_repair_rows"]
    assert audit["qualification_split"] == "test"


def test_detection_qualification_gates_only_calibrated_proposed_rows(tmp_path):
    controller = module("qualification_proposed_only", "src/tools/evaluation/publication_study.py")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    proposed = [
        {"trial_id": "healthy", "run_id": "healthy", "timestamp": 0.,
         "truth": "healthy", "prediction": "healthy", "event_expected": False},
        {"trial_id": "healthy", "run_id": "healthy", "timestamp": 10.,
         "truth": "healthy", "prediction": "healthy", "event_expected": False},
        {"trial_id": "moved", "run_id": "moved", "timestamp": 1., "event_time": 0.,
         "landmark_id": 0, "independent_viewpoint_count": 3,
         "truth": "moved", "prediction": "moved", "event_expected": True,
         "event_applied": True},
        {"trial_id": "missing", "run_id": "missing", "timestamp": 2.,
         "truth": "missing", "prediction": "missing", "event_expected": True,
         "event_applied": True},
        {"trial_id": "degraded", "run_id": "degraded", "timestamp": 3.,
         "truth": "occluded_or_degraded", "prediction": "occluded_or_degraded",
         "event_expected": True, "event_applied": True},
        {"trial_id": "fault", "run_id": "fault", "timestamp": 4.,
         "truth": "robot_fault", "prediction": "robot_fault", "event_expected": True,
         "event_applied": True},
    ]
    baseline_alarm = [
        {"trial_id": "baseline", "run_id": "baseline", "landmark_id": 0,
         "timestamp": timestamp, "truth": "healthy", "prediction": "moved",
         "ablation": "residual_threshold"}
        for timestamp in (0., 1., 2.)]
    (artifacts / "test_decision_windows_proposed.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in proposed))
    (artifacts / "test_decision_windows.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in proposed + baseline_alarm))
    audit = controller.evaluate_qualification(artifacts, "detection")
    assert audit["passed"]
    assert audit["gates"]["false_alarms"]
    assert audit["qualification_split"] == "test"


def test_qualification_manifests_do_not_depend_on_formal_repetitions(tmp_path):
    generator = module("qualification_manifest_generator", "localization_tools/datasets.py")
    controller = module("qualification_manifest_controller", "src/tools/evaluation/publication_study.py")
    diagnosis = tmp_path / "diagnosis.json"
    repair = tmp_path / "repair.json"
    diagnosis.write_text(json.dumps(generator.generate("diagnosis", 1, 1)))
    repair.write_text(json.dumps(generator.generate("repair", 1, 1)))

    detection = tmp_path / "detection.json"
    repair_qualification = tmp_path / "repair_qualification.json"
    controller.qualification_manifest(
        diagnosis, detection, repetitions=2, seed_offset=-7000,
        evaluation_split="test")
    controller.qualification_manifest(
        repair, repair_qualification, repetitions=3, seed_offset=-2000, repair=True,
        evaluation_split="test")

    detection_trials = json.loads(detection.read_text())["trials"]
    repair_trials = json.loads(repair_qualification.read_text())["trials"]
    schema = json.loads(
        (ROOT / "src/tools/datasets/scenarios/trial.schema.json").read_text())
    jsonschema.validate(json.loads(detection.read_text()), schema)
    jsonschema.validate(json.loads(repair_qualification.read_text()), schema)
    assert len(detection_trials) == 52
    assert len(repair_trials) == 78
    assert len({trial["id"] for trial in detection_trials}) == 52
    assert all(trial["split"] == "test" for trial in detection_trials)
    assert all(trial["split"] == "test" for trial in repair_trials)
    assert json.loads(detection.read_text())["qualification_protocol"]["evaluation_split"] == "test"
    assert all(trial["repair_strategy"] == "new_landmark_epoch" for trial in repair_trials)
    assert all(trial["repair_region_policy"] == "observation_induced" for trial in repair_trials)


def test_predeclared_qualification_rounds_are_disjoint_from_each_other_and_formal_seeds(tmp_path):
    generator = module("round_manifest_generator", "localization_tools/datasets.py")
    controller = module("round_manifest_controller", "src/tools/evaluation/publication_study.py")
    diagnosis = tmp_path / "diagnosis.json"
    repair = tmp_path / "repair.json"
    diagnosis.write_text(json.dumps(generator.generate("diagnosis", 10, 5)))
    repair.write_text(json.dumps(generator.generate("repair", 10, 5)))
    formal_seeds = {
        trial["seed"] for path in (diagnosis, repair)
        for trial in json.loads(path.read_text())["trials"]
    }
    round_seeds = {}
    for round_number, offsets in controller.QUALIFICATION_ROUNDS.items():
        paths = []
        for name, source, repetitions, offset, is_repair in (
                ("calibration", diagnosis, 3, offsets["calibration"], False),
                ("detection", diagnosis, 2, offsets["detection"], False),
                ("repair", repair, 3, offsets["repair"], True)):
            target = tmp_path / f"q{round_number}_{name}.json"
            controller.qualification_manifest(
                source, target, repetitions=repetitions, seed_offset=offset,
                repair=is_repair)
            paths.append(target)
        round_seeds[round_number] = {
            trial["seed"] for path in paths
            for trial in json.loads(path.read_text())["trials"]
        }
        assert round_seeds[round_number].isdisjoint(formal_seeds)
    assert round_seeds[1].isdisjoint(round_seeds[2])
    assert round_seeds[7].isdisjoint(round_seeds[6])
    assert round_seeds[8].isdisjoint(round_seeds[7])
    assert round_seeds[9].isdisjoint(round_seeds[8])
    assert round_seeds[10].isdisjoint(round_seeds[9])
    assert round_seeds[11].isdisjoint(round_seeds[10])
    assert round_seeds[12].isdisjoint(round_seeds[11])
    assert controller.QUALIFICATION_ROUNDS[12] == {
        "calibration": 310000, "detection": 320000, "repair": 330000}


def test_qualification_report_requires_both_audits_and_records_hashes(tmp_path):
    controller = module("qualification_report", "src/tools/evaluation/publication_study.py")
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / "detection_qualification.json").write_text(
        json.dumps({"trials": [{"id": "one"}]}))
    detection = tmp_path / "detection_qualification_artifacts"
    detection.mkdir()
    (detection / "detection_qualification_audit.json").write_text(
        json.dumps({"passed": True, "gates": {"moved_recall": True}}))
    partial = controller.write_qualification_report(tmp_path, "abc123")
    assert not partial["ready_to_begin_manuscript"]
    assert partial["manifests"]["detection_qualification"]["trial_count"] == 1

    repair = tmp_path / "repair_qualification_artifacts"
    repair.mkdir()
    (repair / "repair_qualification_audit.json").write_text(
        json.dumps({"passed": True, "gates": {"moved_repair_success": True}}))
    complete = controller.write_qualification_report(tmp_path, "abc123")
    assert complete["ready_to_begin_manuscript"]
    assert (tmp_path / "qualification_report.md").exists()


def test_study_dry_run_validates_manifest_in_one_runner_process(tmp_path, monkeypatch):
    controller = module("single_process_dry_run", "src/tools/evaluation/publication_study.py")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"trials": [{"id": "one"}, {"id": "two"}]}))
    calls = []

    class Result:
        stdout = "first\nsecond\n"

    def fake_command(*arguments, **kwargs):
        calls.append((arguments, kwargs))
        return Result()

    monkeypatch.setattr(controller, "command", fake_command)
    study = controller.Study(tmp_path / "study", retries=1)
    assert study.record(manifest, tmp_path / "out", dry_run=True) == []
    assert len(calls) == 1
    summary = json.loads((tmp_path / "out" / "dry_run_summary.json").read_text())
    assert summary["trial_count"] == 2
    assert summary["commands_validated"] == 2


def test_calibrated_model_freezes_every_runtime_health_control():
    calibration = module("calibrated_model_controls", "src/tools/evaluation/calibrate_models.py")
    rows = []
    states = ["healthy", "moved", "robot_fault", "missing", "occluded_or_degraded"]
    for state_index, state in enumerate(states):
        for index in range(6):
            rows.append({
                "truth": state, "trial_id": f"{state}-{index}", "timestamp": index,
                "range": 1.0, "projected_area": 500., "detection_margin": 40.,
                "innovation_mahalanobis": float(state_index + index),
                "translation_error_xyz": [.01, .01, .01],
                "rotation_error_rpy": [.01, .01, .01]})
    health = calibration.calibrate(rows)["landmark_health_estimator"]["ros__parameters"]
    required = {"residual_threshold", "confirmation_count", "decision_probability",
                "single_neighbor_residual_threshold",
                "minimum_repair_observations", "minimum_moved_viewpoints",
                "miss_grace_seconds", "miss_update_period", "miss_confirmation_count",
                "post_repair_miss_grace_seconds",
                "missing_persistence_count", "repair_boundary_moved_probability",
                "maximum_target_local_neighbor_inconsistency",
                "minimum_robot_fault_neighbor_inconsistency"}
    assert required.issubset(health)
    assert health["missing_persistence_count"] == 12


def test_threshold_calibration_preserves_single_neighbor_safety_ordering():
    calibration = module("calibrated_threshold_controls",
                         "src/tools/evaluation/calibrate_thresholds.py")
    rows = [{"truth": "healthy", "innovation_mahalanobis": float(index)}
            for index in range(20)]
    health = calibration.calibrate(rows)["landmark_health_estimator"]["ros__parameters"]
    assert health["single_neighbor_residual_threshold"] > health["residual_threshold"]
    assert health["single_neighbor_residual_threshold"] == \
        max(5.0, health["residual_threshold"] * (5.0 / 3.0))
    backend = calibration.calibrate(rows)["slam_backend"]["ros__parameters"]
    assert backend["health_candidate_residual_threshold"] == health["residual_threshold"]


def test_controller_has_separate_fit_detection_and_repair_qualification_phases():
    source = (ROOT / "src/tools/evaluation/publication_study.py").read_text()
    assert '"detection_qualification"' in source
    assert '"repair_qualification"' in source
    assert "formal repair is blocked by repair qualification" in source
    assert '"qualification"' in source
    assert '["calibration", "detection_qualification", "repair_qualification"]' in source
    assert '"calibration": -9000' in source
    assert '"detection": -7000' in source
    assert '"repair": -2000' in source
    assert 'first_attempt = len(entry["attempts"])' in source
    assert 'range(first_attempt, self.retries + 1)' in source
    assert 'pilot_validated_count' in source
    assert 'len(successful_wall_seconds) >= required_valid' in source
    assert 'state_key = f"{output.name}/' in source
    assert 'f"timing_pilot/' in source
    assert 'migrated_from_preserved_artifact' in source
    assert 'preserved_trial_root.glob("attempt_*")' in source


def test_publication_moved_metrics_exclude_pre_support_transition_rows():
    evaluator = module("supported_moved_metrics", "src/tools/evaluation/evaluate.py")
    rows = [
        {"run_id": "r", "trial_id": "t", "timestamp": 1., "truth": "moved",
         "prediction": "healthy", "independent_viewpoint_count": 1},
        {"run_id": "r", "trial_id": "t", "timestamp": 2., "truth": "moved",
         "prediction": "healthy", "independent_viewpoint_count": 2},
        {"run_id": "r", "trial_id": "t", "timestamp": 3., "truth": "moved",
         "prediction": "moved", "independent_viewpoint_count": 3},
    ]
    result = evaluator.core_metrics(rows)
    assert result["moved_recall"] == 1.0
    assert result["moved_support_count"] == 1
    assert result["detection_revisits_median"] == 1
