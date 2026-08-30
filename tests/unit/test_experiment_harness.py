import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metrics = load(ROOT / "experiments/evaluation/metrics.py", "experiment_metrics")
harness = load(ROOT / "experiments/runners/harness.py", "experiment_harness")
extract = load(ROOT / "localization_tools/extract_features.py", "extract_features")
milestone = load(ROOT / "src/tools/evaluation/generate_milestone.py", "generate_milestone")
run_study = load(ROOT / "src/tools/evaluation/run_study.py", "run_study")


def health_configuration():
    transition = [0.01] * 25
    for state in range(5):
        transition[state * 5 + state] = 0.96
    return {"landmark_health_estimator": {"ros__parameters": {
        "transition_matrix": transition,
        "emission_feature_means": [0.0] * 25,
        "emission_feature_stddevs": [1.0] * 25,
        "state_prior": [0.96, 0.01, 0.01, 0.01, 0.01],
        "missing_persistence_count": 12,
        "residual_threshold": 12.0,
    }}}


def test_offline_health_scoring_matches_transient_miss_persistence():
    rows = [{"trial_id": "miss", "landmark_id": 0, "timestamp": float(index),
             "was_detected": False, "detection_probability": 0.95}
            for index in range(1, 13)]
    scored = run_study.apply_calibrated_health(rows, health_configuration())
    assert all(row["prediction"] == "occluded_or_degraded" for row in scored[:11])
    assert scored[11]["prediction"] == "missing"


def test_offline_health_scoring_does_not_promote_consistent_neighbor_to_robot_fault():
    row = {"trial_id": "recovery", "landmark_id": 0, "timestamp": 1.0,
           "was_detected": True, "innovation_mahalanobis": 0.5,
           "independent_viewpoint_count": 3,
           "inconsistent_neighbor_landmark_count": 2,
           "neighbor_inconsistency_fraction": 0.8,
           "candidate_pose_dispersion": 0.01, "quality_score": 0.8}
    scored = run_study.apply_calibrated_health([row], health_configuration())
    assert scored[0]["prediction"] == "healthy"


def test_offline_health_scoring_promotes_concurrent_landmarks_to_robot_fault():
    rows = [
        {"trial_id": "fault", "landmark_id": landmark, "timestamp": timestamp,
         "was_detected": True, "innovation_mahalanobis": 25.0,
         "independent_viewpoint_count": 0,
         "inconsistent_neighbor_landmark_count": 0,
         "neighbor_inconsistency_fraction": 0.0,
         "candidate_pose_dispersion": 0.0, "quality_score": 0.8}
        for landmark, timestamp in ((0, 1.0), (1, 1.1))
    ]
    scored = run_study.apply_calibrated_health(rows, health_configuration())
    assert scored[0]["prediction"] == "healthy"
    assert scored[1]["prediction"] == "robot_fault"


def test_multiseed_replication_is_deterministic_and_disjoint():
    scenarios = [{"name": "case", "seed": 17, "world": "static_world"}]
    replicated = harness.replicate_scenarios(scenarios, 3)
    assert [item["name"] for item in replicated] == [
        "case_seed_00", "case_seed_01", "case_seed_02"]
    assert [item["seed"] for item in replicated] == [17, 100017, 200017]
    assert scenarios == [{"name": "case", "seed": 17, "world": "static_world"}]


def test_distribution_rmse_and_missing_values():
    result = metrics.distribution([3, 4, None, float("nan")])
    assert result["count"] == 2
    assert result["mean"] == 3.5
    assert result["rmse"] == math.sqrt(12.5)
    assert result["maximum"] == 4


def test_orientation_error_is_sign_invariant():
    assert metrics.quaternion_error([0, 0, 0, 1], [0, 0, 0, -1]) == 0
    assert math.isclose(metrics.quaternion_error([0, 0, 0, 1], [0, 0, 1, 0]), math.pi)


def test_robot_metrics_report_translation_and_rotation_rpe():
    pose = lambda x, q: {"position": [x, 0., 0.], "quaternion_xyzw": q}
    trajectory = [
        {"timestamp": 0., "estimated_pose": pose(0., [0., 0., 0., 1.]),
         "truth_pose": pose(0., [0., 0., 0., 1.])},
        {"timestamp": 1., "estimated_pose": pose(2., [0., 0., 1., 0.]),
         "truth_pose": pose(1., [0., 0., 0., 1.])},
    ]
    result = metrics.robot_metrics(trajectory, {"event": {}}, [])
    assert result["rpe_translation"]["rmse"] == 1.0
    assert math.isclose(result["rpe_rotation_radians"]["rmse"], math.pi)


def test_robot_recovery_requires_predeclared_post_commit_support():
    pose = lambda error: {
        "position": [error, 0., 0.], "quaternion_xyzw": [0., 0., 0., 1.]}
    trajectory = [
        {"timestamp": float(index), "phase": "failure",
         "estimated_pose": pose(.2), "truth_pose": pose(0.)}
        for index in range(5)]
    trajectory.append({"timestamp": 5., "phase": "post_repair",
                       "estimated_pose": pose(.1), "truth_pose": pose(0.)})
    repairs = [{"timestamp": 5., "repair_committed": True}]
    result = metrics.robot_metrics(trajectory, {"event": {}, "evaluation": {
        "minimum_post_repair_samples": 5}}, repairs)
    assert result["matched_recovery"]["sample_count"] == 1
    assert not result["matched_recovery"]["supported"]
    assert result["matched_recovery"]["after"]["rmse"] is None
    assert result["post_repair_rmse_improvement"] is None


def test_robot_recovery_uses_equal_supported_windows():
    pose = lambda error: {
        "position": [error, 0., 0.], "quaternion_xyzw": [0., 0., 0., 1.]}
    trajectory = [
        {"timestamp": float(index), "phase": "failure",
         "estimated_pose": pose(.2), "truth_pose": pose(0.)}
        for index in range(5)] + [
        {"timestamp": float(index + 5), "phase": "post_repair",
         "estimated_pose": pose(.1), "truth_pose": pose(0.)}
        for index in range(5)]
    repairs = [{"timestamp": 5., "repair_committed": True}]
    result = metrics.robot_metrics(trajectory, {"event": {}, "evaluation": {
        "minimum_post_repair_samples": 5}}, repairs)
    assert result["matched_recovery"]["supported"]
    assert math.isclose(result["post_repair_rmse_improvement"], .1)


def test_moved_average_precision_uses_recorded_posterior():
    rows = [
        {"truth": "moved", "probabilities": {"moved": .9}},
        {"truth": "healthy", "probabilities": {"moved": .8}},
        {"truth": "moved", "probabilities": {"moved": .7}},
    ]
    assert math.isclose(metrics.moved_average_precision(rows), (1. + 2 / 3) / 2)


def test_confusion_matrix_and_binary_health_metrics():
    rows = [{"truth": "healthy", "prediction": "healthy"},
            {"truth": "healthy", "prediction": "moved"},
            {"truth": "moved", "prediction": "moved"},
            {"truth": "moved", "prediction": "healthy"}]
    result = metrics.confusion_metrics(rows)
    assert result["unhealthy_binary"] == {"tp": 1, "tn": 1, "fp": 1, "fn": 1,
        "precision": .5, "recall": .5, "f1": .5, "specificity": .5}
    assert result["balanced_accuracy"] == .5


def test_run_metrics_separate_unsupported_unhealthy_transition_samples():
    decisions = [
        {"truth": "healthy", "prediction": "healthy", "independent_viewpoint_count": 0},
        {"truth": "moved", "prediction": "healthy", "independent_viewpoint_count": 1},
        {"truth": "moved", "prediction": "moved", "independent_viewpoint_count": 3},
    ]
    result = metrics.evaluate_run(
        decisions, [], [], {}, {"minimum_supported_viewpoints": 3})
    health = result["landmark_health"]
    assert health["confusion_matrix"]["moved->healthy"] == 1
    assert health["supported_classification"]["confusion_matrix"] == {
        "healthy->healthy": 1, "moved->moved": 1}
    assert health["unsupported_unhealthy_sample_count"] == 1


def test_class_specific_support_does_not_require_observed_viewpoints_for_absence():
    decisions = [
        {"truth": "missing", "prediction": "missing", "visibility_miss_count": 2},
        {"truth": "occluded_or_degraded", "prediction": "occluded_or_degraded",
         "low_quality_observation_count": 2},
        {"truth": "robot_fault", "prediction": "robot_fault",
         "inconsistent_neighbor_landmark_count": 2},
        {"truth": "moved", "prediction": "moved", "independent_viewpoint_count": 3},
    ]
    health = metrics.evaluate_run(decisions, [], [], {}, {})["landmark_health"]
    assert health["supported_classification"]["sample_count"] == 4
    assert health["unsupported_unhealthy_sample_count"] == 0
    assert health["support_coverage_by_class"]["missing"] == {
        "supported": 1, "total": 1}


def test_healthy_recovery_requires_first_post_transition_detection_for_support():
    decisions = [
        {"run_id": "r", "landmark_id": 0, "timestamp": 1., "truth": "healthy",
         "prediction": "healthy", "was_detected": True},
        {"run_id": "r", "landmark_id": 0, "timestamp": 2.,
         "truth": "occluded_or_degraded", "prediction": "occluded_or_degraded",
         "visibility_miss_count": 4, "was_detected": False},
        {"run_id": "r", "landmark_id": 0, "timestamp": 3., "truth": "healthy",
         "prediction": "occluded_or_degraded", "was_detected": False},
        {"run_id": "r", "landmark_id": 0, "timestamp": 4., "truth": "healthy",
         "prediction": "healthy", "was_detected": True},
    ]
    health = metrics.evaluate_run(decisions, [], [], {}, {})["landmark_health"]
    assert health["false_degradation_rate"] == 1 / 3
    assert health["supported_classification"]["false_degradation_rate"] == 0.0
    assert health["unsupported_healthy_recovery_sample_count"] == 1


def test_health_truth_becomes_healthy_after_committed_epoch_repair():
    decisions = [
        {"timestamp": 6., "landmark_id": 1, "truth": "moved", "prediction": "moved",
         "independent_viewpoint_count": 3},
        {"timestamp": 9., "landmark_id": 1, "truth": "moved", "prediction": "healthy",
         "independent_viewpoint_count": 0},
    ]
    repairs = [{"timestamp": 8., "repair_committed": True, "affected_state_ids": [1]}]
    scenario = {"event": {"affected_tag_id": 1}}
    health = metrics.evaluate_run(decisions, [], repairs, scenario, {})["landmark_health"]
    assert health["confusion_matrix"] == {"healthy->healthy": 1, "moved->moved": 1}
    assert health["post_repair_reclassified_sample_count"] == 1


def test_health_decision_at_commit_stamp_remains_precommit_truth():
    decisions = [{"timestamp": 8., "landmark_id": 1, "truth": "moved",
                  "prediction": "moved", "independent_viewpoint_count": 3}]
    repairs = [{"timestamp": 8., "repair_committed": True,
                "affected_state_ids": [1]}]
    adjusted, count = metrics.repair_phase_health_truth(
        decisions, repairs, {"event": {"affected_tag_id": 1}})
    assert adjusted[0]["truth"] == "moved"
    assert count == 0


def test_event_matching_and_detection_latency():
    scenario = {"event": {"label": "translated", "time_seconds": 5.,
                           "affected_tag_id": 7},
                "expected": {"diagnosis": "moved"}}
    rows = [{"timestamp": 5.5, "landmark_id": 7, "prediction": "healthy"},
            {"timestamp": 7.0, "landmark_id": 7, "prediction": "moved"}]
    result = metrics.event_metrics(rows, scenario)
    assert result["detected_count"] == 1
    assert result["median_latency_seconds"] == 2.0


def test_event_latency_uses_applied_simulator_time_after_warmup_delay():
    scenario = {"event": {"label": "removed", "time_seconds": 5.,
                           "affected_tag_id": 7},
                "expected": {"diagnosis": "missing"}}
    rows = [{"timestamp": 11.0, "landmark_id": 7, "prediction": "healthy",
             "event_applied": True, "event_time": 10.0},
            {"timestamp": 12.0, "landmark_id": 7, "prediction": "missing",
             "event_applied": True, "event_time": 10.0}]

    result = metrics.event_metrics(rows, scenario)

    assert result["median_latency_seconds"] == 2.0


def test_repair_success_uses_configured_threshold():
    scenario = {"event": {"time_seconds": 5., "affected_tag_id": 1},
                "expected": {"repair": True}}
    repairs = [{"timestamp": 8., "repair_committed": True}]
    decisions = [{"timestamp": 7., "landmark_id": 1, "translation_error": .3},
                 {"timestamp": 9., "landmark_id": 1, "translation_error": .08}]
    result = metrics.repair_metrics(repairs, decisions, scenario, .1)
    assert result["repair_success_rate"] == 1.0
    assert result["position_error_before"]["maximum"] == .3


def test_repair_qualification_rejects_absolute_accuracy_regression():
    scenario = {"event": {"time_seconds": 5., "affected_tag_id": 1},
                "expected": {"repair": True}}
    repairs = [{"timestamp": 8., "repair_committed": True}]
    decisions = [{"timestamp": 7., "landmark_id": 1, "translation_error": .03},
                 {"timestamp": 9., "landmark_id": 1, "translation_error": .04}]
    result = metrics.repair_metrics(repairs, decisions, scenario, .1)
    assert result["repair_success_rate"] == 0.0
    assert result["absolute_accuracy_nonworsening_rate"] == 0.0


def test_rotated_repair_uses_rotation_as_primary_accuracy_and_position_as_safety_gate():
    scenario = {"event": {"label": "rotated", "time_seconds": 5.,
                           "affected_tag_id": 1},
                "expected": {"repair": True}}
    repairs = [{"timestamp": 8., "repair_committed": True}]
    decisions = [
        {"timestamp": 7., "landmark_id": 1, "translation_error": .037,
         "rotation_error": .52},
        {"timestamp": 9., "landmark_id": 1, "translation_error": .039,
         "rotation_error": .043},
    ]
    result = metrics.repair_metrics(repairs, decisions, scenario, .1, .1)
    assert result["primary_accuracy_error"] == "rotation"
    assert result["repair_success_rate"] == 1.0
    assert result["absolute_accuracy_nonworsening_rate"] == 1.0
    assert result["position_accuracy_nonworsening_rate"] == 0.0
    assert result["rotation_accuracy_nonworsening_rate"] == 1.0


def test_rotated_repair_still_rejects_unsafe_translation():
    scenario = {"event": {"label": "rotated", "time_seconds": 5.,
                           "affected_tag_id": 1},
                "expected": {"repair": True}}
    repairs = [{"timestamp": 8., "repair_committed": True}]
    decisions = [
        {"timestamp": 7., "landmark_id": 1, "translation_error": .04,
         "rotation_error": .5},
        {"timestamp": 9., "landmark_id": 1, "translation_error": .12,
         "rotation_error": .04},
    ]
    result = metrics.repair_metrics(repairs, decisions, scenario, .1, .1)
    assert result["repair_success_rate"] == 0.0


def test_temporary_event_truth_ends_with_injection_window():
    event = {"label": "occluded", "time_seconds": 5., "duration_seconds": 2.}
    assert extract.event_active(event, 5.)
    assert extract.event_active(event, 6.999)
    assert not extract.event_active(event, 7.)


def test_extraction_uses_runtime_visibility_miss_count():
    class Health:
        dominant_evidence = ["visibility_miss_count=9"]

    assert extract.recorded_visibility_miss_count(Health()) == 9


def test_robot_fault_rejects_landmark_truth_fixture():
    _, scenarios = harness.generate_suite("smoke", 1)
    robot_fault = next(item for item in scenarios if item["event"]["label"] == "robot_pose_fault")
    invalid = dict(robot_fault)
    invalid["event"] = dict(invalid["event"], affected_tag_id=0)
    try:
        harness.validate_scenario(invalid)
    except ValueError as error:
        assert "must not identify" in str(error)
        return
    assert False, "robot-only fault accepted landmark truth"


def test_robot_fault_is_injected_on_the_pose_stream_consumed_by_slam():
    launch = (ROOT / "src/bringup/launch/simulation.launch.py").read_text()
    assert "('odometry/filtered','/odom_nominal')" in launch
    assert "name='odom_fault_injector'" in launch
    assert "('wheel_odom','/odom_nominal'),('raw_odom','/odom')" in launch


def test_scenario_warmup_leaves_post_event_evidence_in_short_trials():
    launch = (ROOT / "src/bringup/launch/simulation.launch.py").read_text()
    assert "DeclareLaunchArgument('event_warmup_observations', default_value='6')" in launch
    assert "LaunchConfiguration('event_warmup_observations')" in launch


def test_repair_metrics_report_publication_locality_and_validation_fields():
    scenario = {"event": {"time_seconds": 5., "affected_tag_id": 1},
                "expected": {"repair": True}}
    repairs = [{"timestamp": 8., "repair_committed": True,
                "held_out_pixel_rmse_before": 4., "held_out_pixel_rmse_after": 2.,
                "localized_graph_fraction": .2, "local_to_global_error_ratio": 1.02,
                "local_optimization_seconds": .01, "global_optimization_seconds": .04,
                "optimization_duration_seconds": .02,
                "local_to_global_runtime_ratio": .4}]
    result = metrics.repair_metrics(repairs, [], scenario, .1)
    assert result["held_out_pixel_rmse_before"]["mean"] == 4.
    assert result["held_out_pixel_rmse_after"]["mean"] == 2.
    assert result["localized_graph_fraction"]["mean"] == .2
    assert result["local_optimization_seconds"]["mean"] == .01
    assert result["global_optimization_seconds"]["mean"] == .04


def test_case_result_distinguishes_completion_from_scientific_success():
    scenario = {"expected": {"diagnosis": "moved", "repair": True}}
    result = {"events": {"detection_rate": 1.0}, "repair": {
        "repair_success_rate": 0.0, "absolute_accuracy_nonworsening_rate": 1.0},
        "landmark_health": {}}
    assert harness.case_result(scenario, result) == "PARTIAL"


def test_repair_case_requires_supported_nonworsening_robot_recovery():
    scenario = {"expected": {"diagnosis": "moved", "repair": True}}
    result = {"events": {"detection_rate": 1.0}, "repair": {
        "repair_success_rate": 1.0, "absolute_accuracy_nonworsening_rate": 1.0},
        "landmark_health": {}, "robot": {"matched_recovery": {
            "supported": False}, "post_repair_rmse_improvement": None}}
    assert harness.case_result(scenario, result) == "PARTIAL"
    result["robot"]["matched_recovery"]["supported"] = True
    result["robot"]["post_repair_rmse_improvement"] = 0.0
    assert harness.case_result(scenario, result) == "PASS"


def test_milestone_generator_writes_dashboard_and_manuscript(tmp_path):
    (tmp_path / "metrics").mkdir()
    (tmp_path / "tables").mkdir()
    (tmp_path / "metrics/aggregate_metrics.json").write_text(json.dumps({
        "successful_count": 1, "run_count": 1, "failed_count": 0}))
    (tmp_path / "tables/scenario_results.csv").write_text(
        "scenario,world,seed,scientific_result,ate_rmse_m,rpe_translation_rmse_m,"
        "rpe_rotation_rmse_rad,landmark_rmse_m,detection_latency_seconds,repair_success,"
        "localized_graph_fraction,local_optimization_seconds,global_optimization_seconds\n"
        "case_one,static_world,1,PASS,0.1,0.01,0.02,0.03,1.0,1.0,0.2,0.01,0.03\n")
    report = milestone.generate(tmp_path)
    assert report.is_file()
    assert "preliminary single-seed" in report.read_text()
    assert (tmp_path / "manuscript/main.tex").is_file()
    assert "case\\_one" in (tmp_path / "manuscript/generated/scenario_results.tex").read_text()


def test_nearest_alignment_respects_tolerance_and_missing_data():
    records = [(1.0, "a"), (2.0, "b")]
    assert extract.nearest(records, 1.04, .05) == "a"
    assert extract.nearest(records, 1.2, .05) is None
    assert extract.nearest([], 1.0, .1) is None


def test_world_to_odom_alignment_preserves_nonzero_pose_at_recording_start():
    world_robot = {"position": [4.0, 3.0, 0.0],
                   "quaternion_xyzw": extract.rpy_quaternion(0.0, 0.0, 1.0)}
    odom_robot = {"position": [1.0, 0.0, 0.0],
                  "quaternion_xyzw": extract.rpy_quaternion(0.0, 0.0, 0.2)}
    world_odom = extract.compose_record(
        world_robot, extract.inverse_record(odom_robot))

    aligned = extract.align_record(world_robot, world_odom)

    assert all(math.isclose(actual, expected, abs_tol=1e-9)
               for actual, expected in zip(aligned["position"],
                                           odom_robot["position"]))
    assert math.isclose(
        extract.quaternion_record_angle(aligned["quaternion_xyzw"],
                                        odom_robot["quaternion_xyzw"]),
        0.0, abs_tol=1e-7)


def pose_message(x, y=0.0, yaw=0.0):
    position = SimpleNamespace(x=x, y=y, z=0.0)
    orientation = SimpleNamespace(x=0.0, y=0.0,
                                  z=math.sin(yaw / 2), w=math.cos(yaw / 2))
    return SimpleNamespace(pose=SimpleNamespace(
        pose=SimpleNamespace(position=position, orientation=orientation)))


def test_robust_alignment_uses_only_pre_fault_pairs_and_rejects_outlier():
    truth = [(float(index), pose_message(float(index) + 1.0))
             for index in range(10)]
    raw = [(float(index), pose_message(float(index))) for index in range(10)]
    raw[2] = (2.0, pose_message(20.0))
    for index in range(6, 10):
        raw[index] = (float(index), pose_message(float(index) + 0.35))

    origin, audit = extract.robust_world_to_odom(
        truth, raw, event_time=6.0, tolerance=0.01)

    assert math.isclose(origin["position"][0], 1.0, abs_tol=1e-9)
    assert audit["pair_count"] == 6
    assert audit["inlier_count"] == 5
    assert audit["rejected_pair_count"] == 1
    assert max(audit["selected_truth_timestamps"]) < audit["event_time"]


def test_robust_alignment_fails_without_five_pre_fault_inliers():
    truth = [(float(index), pose_message(float(index))) for index in range(4)]
    raw = [(float(index), pose_message(float(index))) for index in range(4)]

    try:
        extract.robust_world_to_odom(truth, raw, event_time=4.0, tolerance=0.01)
    except ValueError as error:
        assert "insufficient pre-fault alignment pairs" in str(error)
        return
    assert False, "alignment accepted fewer than five pre-fault pairs"


def test_suite_generation_is_deterministic_and_split_separated():
    defaults_a, first = harness.generate_suite("smoke", 1234)
    defaults_b, second = harness.generate_suite("smoke", 1234)
    assert first == second
    assert [item["seed"] for item in first] == list(range(1234, 1239))
    assert all(item["split"] == "development" for item in first)
    assert defaults_a == defaults_b


def test_mentor_demo_has_exactly_eleven_unique_cases_and_seeds():
    _, scenarios = harness.generate_suite("mentor_demo")
    assert len(scenarios) == 11
    assert len({item["name"] for item in scenarios}) == 11
    assert len({item["seed"] for item in scenarios}) == 11
    assert {item["expected"]["diagnosis"] for item in scenarios} >= {
        "healthy", "moved", "robot_fault", "missing", "occluded_or_degraded"}
    assert sum(item["expected"]["diagnosis"] == "healthy" for item in scenarios) == 2


def test_standard_suite_size_is_bounded():
    _, scenarios = harness.generate_suite("standard")
    assert 30 <= len(scenarios) <= 100


def test_malformed_scenario_is_rejected():
    bad = {"name": "bad", "seed": -1}
    try:
        harness.validate_scenario(bad)
    except Exception:
        return
    assert False, "malformed scenario was accepted"


def test_trial_manifest_preserves_evaluation_configuration():
    defaults, scenarios = harness.generate_suite("smoke", 1)
    manifest = harness.trial_manifest(defaults, scenarios[0])
    assert manifest["trials"][0]["evaluation"]["alignment_tolerance_seconds"] == .1
    json.dumps(manifest)


def test_custom_scenario_merges_predeclared_evaluation_defaults():
    _, scenarios = harness.custom_scenario(
        ROOT / "experiments/config/static_repair_scenario.yaml")
    assert scenarios[0]["evaluation"]["minimum_post_repair_samples"] == 5


def test_world_specific_old_landmark_pose_is_validated():
    _, scenarios = harness.custom_scenario(
        ROOT / "experiments/config/cluttered_repair_scenario.yaml")
    assert scenarios[0]["trajectory_config"] == "trajectory_cluttered_office.yaml"
    invalid = dict(scenarios[0])
    invalid["event"] = dict(invalid["event"])
    invalid["event"]["old_pose_xyz_rpy"] = [0., 0., 0., 0., 0., 0.]
    try:
        harness.validate_scenario(invalid)
    except ValueError as error:
        assert "disagrees" in str(error)
        return
    assert False, "world/landmark pose mismatch was accepted"


def test_trajectory_preflight_detects_stuck_robot():
    pose = lambda x: {"position": [x, 0., 0.], "quaternion_xyzw": [0., 0., 0., 1.]}
    trajectory = [{"timestamp": i * .1, "truth_pose": pose(0.), "estimated_pose": pose(0.),
                   "command_linear_x": .3, "raw_odometry_absolute_error": .01}
                  for i in range(10)]
    result = metrics.robot_metrics(trajectory, {"event": {}}, [])
    assert result["trajectory_preflight"]["stuck_fraction"] == 1.0
    assert not result["trajectory_preflight"]["passed"]
