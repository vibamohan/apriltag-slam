import importlib
import importlib.util
from pathlib import Path
import subprocess


EVALUATION = Path(__file__).resolve().parents[1] / "evaluation"


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, EVALUATION / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = load_module("analyze_qualification_failures")
readiness = load_module("check_remediation_readiness")
manifest = load_module("generate_remediation_manifest")
report = load_module("generate_remediation_report")
study = load_module("run_study")
calibration = load_module("calibrate_models")


trials = importlib.import_module("localization_tools.run_trials")


def test_trial_cleanup_kills_orphans_after_launch_parent_exits():
    process = subprocess.Popen(
        ["sh", "-c", "trap '' INT TERM; sleep 30 &"],
        start_new_session=True)
    process.wait(timeout=2.0)
    assert trials.process_group_exists(process.pid)
    result = trials.stop_process(
        process, interrupt_timeout=0.1, terminate_timeout=0.1,
        kill_timeout=2.0)
    assert result["already_exited"]
    assert result["group_empty"]
    assert result["signals"] == ["SIGINT", "SIGTERM", "SIGKILL"]


def test_validated_recording_log_is_partial_and_reports_exact_counts(tmp_path):
    log = tmp_path / "gazebo.md"
    trial_dir = tmp_path / "trial"
    trial_dir.mkdir()
    metadata = {
        "run_id": "run-1", "source_manifest": "/manifest.json",
        "trial": {"id": "trial-1", "world": "corridor_world", "condition": "moved",
                  "seed": 7, "event": {"label": "translated"},
                  "trajectory_config": "trajectory.yaml", "mutation_enabled": True,
                  "camera_noise_stddev": 0.003, "ablation": "proposed",
                  "repair_strategy": "new_landmark_epoch",
                  "repair_region_policy": "observation_induced",
                  "expected": {"diagnosis": "moved", "repair": True}},
        "simulated_interval": {"elapsed_seconds": 40.0, "start_seconds": 2.0,
                               "end_seconds": 42.0, "wall_seconds": 50.0,
                               "missed_clock_samples": 0},
        "recorded_duration_seconds": 55.0,
        "vision_rate_evidence": {"rates_hz": {"/camera/image_raw": 10.0},
                                 "zero_frame_loss": True, "minimum_hz": 9.5},
        "message_counts": {"/repair_proposals": 0, "/repair_status": 0,
                           "/camera/image_raw": 400},
        "orchestration": {"simulation_shutdown": {"signals": ["SIGINT"],
                                                    "group_returncode": 0,
                                                    "group_empty": True}},
    }
    marker = trials.append_validated_recording_log(metadata, trial_dir, log)
    content = log.read_text()
    assert marker["run_id"] == "run-1"
    assert "Result: PARTIAL" in content
    assert "`/repair_proposals=0`" in content
    assert "expected repair opportunity" in content
    assert "Q11 remains locked" in content


def test_vision_failure_details_names_zero_frame_loss():
    evidence = {
        "minimum_hz": 9.5, "deficient_topics_hz": {},
        "study_interval_cadence": {
            "/camera/image_raw": {"dropped_intervals": 0,
                                  "expected_intervals": 399},
            "/tag_detections": {"dropped_intervals": 2,
                                "expected_intervals": 398},
        },
    }
    assert trials.vision_qualification_failure_details(evidence) == (
        "/tag_detections dropped 2 of 398 expected study intervals")


def test_failed_recording_log_preserves_exact_reason_and_missing_counts(tmp_path,
                                                                       monkeypatch):
    output = tmp_path / "results"
    trial_dir = output / "trial-1"
    trial_dir.mkdir(parents=True)
    metadata = {
        "run_id": "run-fail", "source_manifest": "/manifest.json",
        "duration_seconds": 40.0,
        "trial": {"id": "trial-1", "world": "corridor_world",
                  "condition": "static", "seed": 9, "event": {"label": "static"},
                  "trajectory_config": "trajectory.yaml", "mutation_enabled": False,
                  "camera_noise_stddev": 0.003, "ablation": "proposed",
                  "repair_strategy": "new_landmark_epoch",
                  "repair_region_policy": "observation_induced"},
    }
    (trial_dir / "trial.json").write_text(__import__("json").dumps(metadata))
    fake_source = tmp_path / "src" / "tools" / "datasets" / "run_trials.py"
    fake_source.parent.mkdir(parents=True)
    log = tmp_path / "notes" / "gazebo-failure-log.md"
    log.parent.mkdir()
    log.write_text("")
    monkeypatch.setattr(trials, "__file__", str(fake_source))
    marker = trials.append_failed_recording_log(
        TimeoutError("missing topics: ['/odom']"),
        ["run_trials.py", "/manifest.json", str(output), "--trial", "trial-1"])
    content = log.read_text()
    assert marker["result"] == "FAIL"
    assert "TimeoutError: missing topics: ['/odom']" in content
    assert "missing events are not converted to zero" in content
    assert "Q11 remains locked" in content


def test_readiness_checks_are_inclusive_and_fail_closed():
    for name, (comparison, threshold) in readiness.MARGINS.items():
        assert readiness.check(name, threshold, comparison, threshold)["passed"]
        assert not readiness.check(name, None, comparison, threshold)["passed"]


def test_false_alarm_episode_requires_one_second_of_contiguous_moved_predictions():
    common = {"trial_id": "trial", "landmark_id": 7, "truth": "healthy",
              "world": "corridor", "condition": "baseline"}
    rows = [
        {**common, "timestamp": 0.0, "prediction": "moved"},
        {**common, "timestamp": 0.9, "prediction": "moved"},
        {**common, "timestamp": 1.0, "prediction": "healthy"},
        {**common, "timestamp": 2.0, "prediction": "moved"},
        {**common, "timestamp": 3.0, "prediction": "moved"},
    ]
    episodes = audit.false_alarm_episodes(rows)
    assert len(episodes) == 1
    assert episodes[0]["start"] == 2.0
    assert episodes[0]["duration"] == 1.0


def test_detection_audit_counts_only_supported_moved_misses():
    rows = [
        {"trial_id": "a", "landmark_id": 1, "truth": "moved", "prediction": "healthy",
         "independent_viewpoint_count": 3},
        {"trial_id": "b", "landmark_id": 1, "truth": "moved", "prediction": "healthy",
         "independent_viewpoint_count": 2},
        {"trial_id": "c", "landmark_id": 1, "truth": "moved", "prediction": "moved",
         "independent_viewpoint_count": 3},
    ]
    result = audit.detection_audit(rows)
    assert result["supported_moved_miss_count"] == 1
    assert result["supported_moved_misses_by_prediction"] == {"healthy": 1}


def test_detection_audit_excludes_comparator_rows_when_proposed_is_present():
    common = {"trial_id": "a", "landmark_id": 1, "truth": "moved",
              "prediction": "healthy", "independent_viewpoint_count": 3}
    result = audit.detection_audit([
        {**common, "ablation": "proposed"},
        {**common, "ablation": "residual_threshold"},
    ])
    assert result["supported_moved_miss_count"] == 1


def health_configuration():
    identity = [float(source == destination)
                for source in range(5) for destination in range(5)]
    means = [
        0., .5, 0., .01, 1.,
        2., .5, 0., .01, 1.,
        2., .5, 1., .01, 1.,
        0., 0., 0., 0., 0.,
        0., 0., 0., 0., 0.,
    ]
    return {"landmark_health_estimator": {"ros__parameters": {
        "transition_matrix": identity,
        "emission_feature_means": means,
        "emission_feature_stddevs": [.1] * 25,
        "state_prior": [.94, .02, .01, .01, .02],
        "residual_threshold": 3., "single_neighbor_residual_threshold": 5.,
        "incoherent_candidate_residual_threshold": 22.,
        "minimum_moved_viewpoints": 3,
        "minimum_moved_candidate_dispersion": .002,
        "maximum_single_neighbor_candidate_dispersion": .03,
        "minimum_moved_translation": .035, "minimum_moved_rotation": .15,
        "maximum_target_local_neighbor_inconsistency": .725,
        "minimum_robot_fault_neighbors": 2,
        "minimum_robot_fault_neighbor_inconsistency": .75,
        "robot_fault_consensus_window_seconds": .2,
        "candidate_peer_memory_seconds": 3., "candidate_dominance_ratio": 1.15,
        "moved_latch_confirmation_count": 4,
    }}}


def decision(timestamp, landmark, innovation, translation):
    return {
        "trial_id": "trial", "landmark_id": landmark, "map_version": 0,
        "ablation": "proposed", "timestamp": timestamp, "was_detected": True,
        "innovation_mahalanobis": innovation, "independent_viewpoint_count": 3,
        "inconsistent_neighbor_landmark_count": 0,
        "neighbor_inconsistency_fraction": 0., "candidate_pose_dispersion": .01,
        "candidate_reference_translation": translation,
        "candidate_reference_rotation": 0., "quality_score": .5,
        "truth": "moved" if landmark == 1 else "healthy",
    }


def test_calibrated_health_latches_confirmed_move_until_map_version_changes():
    rows = [decision(index * .2, 1, 10., .10) for index in range(4)]
    rows.append(decision(.8, 1, .1, 0.))
    scored = study.apply_calibrated_health(rows, health_configuration())
    assert scored[-1]["prediction"] == "moved"


def test_peer_candidate_motion_prevents_graph_drift_move_latch():
    rows = []
    for index in range(5):
        timestamp = index * .2
        rows.extend([decision(timestamp, 0, .1, .10),
                     decision(timestamp, 1, 10., .10)])
    scored = study.apply_calibrated_health(rows, health_configuration())
    target = [row for row in scored if row["landmark_id"] == 1]
    assert all(row["prediction"] != "moved" for row in target)


def test_detection_audit_decomposes_robot_fault_override_evidence():
    row = {"trial_id": "a", "landmark_id": 1, "truth": "moved",
           "prediction": "robot_fault", "world": "static_world",
           "condition": "rotated_30deg", "independent_viewpoint_count": 3,
           "innovation_mahalanobis": 30.0, "candidate_pose_dispersion": 0.01,
           "candidate_reference_translation": 0.01,
           "candidate_reference_rotation": 0.3,
           "inconsistent_neighbor_landmark_count": 2,
           "neighbor_inconsistency_fraction": 0.8}
    result = audit.detection_audit([row])
    causal = result["robot_fault_miss_causal_audit"]
    assert causal["count"] == 1
    assert causal["target_local_gate_count"] == 0
    assert causal["direct_shared_fault_gate_count"] == 1
    assert causal["target_local_rejection_counts"]["target_neighbor_fraction"] == 1
    assert result["supported_moved_miss_strata"] == [{
        "world": "static_world", "condition": "rotated_30deg",
        "prediction": "robot_fault", "count": 1}]


def test_repair_audit_exposes_nonpositive_commit_and_rejection_reason():
    rows = [
        {"trial_id": "a", "truth": "moved", "world": "corridor", "condition": "translated",
         "repair_committed": False, "rollback_reason": "held_out_validation_failed"},
        {"trial_id": "a", "truth": "moved", "world": "corridor", "condition": "translated",
         "repair_committed": True, "recovery_improvement": -0.25,
         "position_error_before": 1.0, "position_error_after": 1.25,
         "held_out_pixel_rmse_before": 4.0, "held_out_pixel_rmse_after": 2.5},
    ]
    result = audit.repair_audit(rows)
    assert result["moved_trials"][0]["rejection_reasons"] == {
        "held_out_validation_failed": 1}
    assert result["nonpositive_recovery_commits"][0]["recovery_improvement"] == -0.25


def test_focused_manifest_uses_fresh_seeds_and_only_target_strata(tmp_path):
    source = tmp_path / "source.json"
    target = tmp_path / "focused.json"
    source.write_text('{"trials": ['
                      '{"id":"a","world":"static_world","condition":"static",'
                      '"seed":10,"split":"train","ablation":"proposed"},'
                      '{"id":"b","world":"static_world","condition":"missing",'
                      '"seed":20,"split":"train","ablation":"proposed"}]}' )
    assert manifest.generate(source, target, 2, 1000, False) == 2
    trials = __import__("json").loads(target.read_text())["trials"]
    assert [trial["seed"] for trial in trials] == [1010, 1011]
    assert {trial["condition"] for trial in trials} == {"static"}


def test_focused_manifest_can_omit_validated_trials(tmp_path):
    source = tmp_path / "source.json"
    target = tmp_path / "focused.json"
    completed = tmp_path / "results" / "done"
    completed.mkdir(parents=True)
    source.write_text('{"trials": ['
                      '{"id":"a","world":"static_world","condition":"static",'
                      '"seed":10,"split":"train","ablation":"proposed"}]}')
    first = tmp_path / "first.json"
    manifest.generate(source, first, 2, 1000, False)
    done_id = __import__("json").loads(first.read_text())["trials"][0]["id"]
    (completed / "trial.json").write_text(__import__("json").dumps(
        {"status": "validated", "trial": {"id": done_id}}))
    assert manifest.generate(source, target, 2, 1000, False,
                             tmp_path / "results") == 1


def test_focused_repair_manifest_forces_graph_mutation(tmp_path):
    source = tmp_path / "source.json"
    target = tmp_path / "focused.json"
    source.write_text('{"trials": ['
                      '{"id":"a","world":"static_world",'
                      '"condition":"rotated_60deg","seed":10,"split":"test",'
                      '"ablation":"proposed","mutation_enabled":false,'
                      '"repair_strategy":"new_landmark_epoch",'
                      '"repair_region_policy":"observation_induced",'
                      '"event":{"label":"rotated"},'
                      '"expected":{"diagnosis":"moved","repair":false}}]}')
    assert manifest.generate(source, target, 1, 1000, True) == 1
    trial = __import__("json").loads(target.read_text())["trials"][0]
    assert trial["mutation_enabled"] is True
    assert trial["expected"]["repair"] is True


def test_focused_manifest_can_filter_conditions(tmp_path):
    source = tmp_path / "source.json"
    target = tmp_path / "focused.json"
    source.write_text('{"trials": ['
                      '{"id":"a","world":"static_world","condition":"rotated_10deg",'
                      '"seed":10,"split":"test","ablation":"proposed"},'
                      '{"id":"b","world":"static_world","condition":"rotated_60deg",'
                      '"seed":20,"split":"test","ablation":"proposed"}]}')
    assert manifest.generate(source, target, 1, 1000, False,
                             conditions={"rotated_60deg"}) == 1
    trial = __import__("json").loads(target.read_text())["trials"][0]
    assert trial["condition"] == "rotated_60deg"


def test_remediation_report_requires_every_manifest_trial_and_matching_seed(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    results = tmp_path / "results"
    results.mkdir()
    manifest_path.write_text('{"trials":[{"id":"a","seed":7},{"id":"b","seed":8}]}')
    (results / "a").mkdir()
    (results / "a" / "trial.json").write_text(
        '{"status":"validated","trial":{"id":"a","seed":7}}')
    evidence = report.validated_evidence(manifest_path, results)
    assert evidence["validated_trial_count"] == 1
    assert evidence["missing_trials"] == ["b"]
    assert not evidence["complete"]
    (results / "b").mkdir()
    (results / "b" / "trial.json").write_text(
        '{"status":"validated","trial":{"id":"b","seed":9}}')
    evidence = report.validated_evidence(manifest_path, results)
    assert evidence["invalid_trials"][0]["expected_seed"] == 8
    assert not evidence["complete"]
