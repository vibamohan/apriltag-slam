import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import uuid

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_module(path, name):
    if str(path).endswith("localization_tools/datasets.py"):
        return importlib.import_module("localization_tools.datasets")
    if str(path).endswith("localization_tools/run_trials.py"):
        return importlib.import_module("localization_tools.run_trials")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_formal_manifest_allows_expected_visibility_misses():
    generator = load_module(
        ROOT / "localization_tools/datasets.py", "manifest_generator")
    assert "/visibility_expectations" in generator.REQUIRED
    assert "/landmark_health" in generator.REQUIRED
    assert "/landmark_observations" not in generator.REQUIRED
    assert "/tag_detections" not in generator.REQUIRED
    assert "/map_odom" not in generator.REQUIRED
    assert "/graph_diagnostics" not in generator.REQUIRED


def test_trial_readiness_requires_complete_evidence_path_not_detection(monkeypatch):
    runner = load_module(ROOT / "localization_tools/run_trials.py", "trial_runner")
    calls = []

    class Simulation:
        @staticmethod
        def poll():
            return None

    def successful_echo(command, **kwargs):
        calls.append(command)

    monkeypatch.setattr(runner.subprocess, "run", successful_echo)
    ready = runner.wait_until_ready({}, Simulation(), timeout=1.0)
    assert ready == list(runner.READINESS_TOPICS)
    assert [call[3] for call in calls] == list(runner.READINESS_TOPICS)
    assert "/tag_detections" not in ready
    assert "/landmark_observations" not in ready
    assert "/raw_odom" in ready
    assert "/ground_truth/odom" in ready


def test_post_recorder_alignment_evidence_requires_matched_samples(monkeypatch):
    runner = load_module(ROOT / "localization_tools/run_trials.py", "alignment_runner")
    monkeypatch.setattr(
        runner, "collect_alignment_samples",
        lambda *_args, **_kwargs: {
            "/raw_odom": [1.0, 2.0, 3.0, 4.0, 5.0],
            "/ground_truth/odom": [1.01, 2.01, 3.01, 4.01, 5.01]})
    evidence = runner.wait_for_alignment_evidence(object(), object(), object())

    assert evidence["required_sample_count"] == 5
    assert len(evidence["matches"]) == 5
    assert max(match["delta_seconds"] for match in evidence["matches"]) < 0.011


def test_vision_rate_qualification_preserves_sub_target_runs_as_evidence():
    runner = load_module(ROOT / "localization_tools/run_trials.py", "rate_runner")
    interval = {"elapsed_seconds": 10.0}
    evidence = runner.vision_rate_evidence(
        {"/camera/image_raw": 200, "/tag_detections": 195}, interval)
    assert evidence["rates_hz"] == {
        "/camera/image_raw": 20.0, "/tag_detections": 19.5}
    assert evidence["minimum_hz"] == 9.5
    assert evidence["qualified"] is True
    assert evidence["deficient_topics_hz"] == {}

    evidence = runner.vision_rate_evidence(
        {"/camera/image_raw": 105, "/tag_detections": 94}, interval)
    assert evidence["qualified"] is False
    assert evidence["deficient_topics_hz"] == {"/tag_detections": 9.4}


def test_simulation_time_cadence_detects_frame_loss_and_reports_wall_rate():
    runner = load_module(ROOT / "localization_tools/run_trials.py", "cadence_runner")
    complete = [index / 10.0 for index in range(101)]
    detector = complete.copy()
    detector.pop(50)
    cadence = runner.cadence_evidence({
        "/camera/image_raw": complete,
        "/tag_detections": detector,
    })
    evidence = runner.vision_rate_evidence(
        {"/camera/image_raw": 101, "/tag_detections": 100},
        {"elapsed_seconds": 10.0, "wall_seconds": 100.0,
         "vision_cadence": cadence})
    assert cadence["/camera/image_raw"]["dropped_intervals"] == 0
    assert cadence["/tag_detections"]["dropped_intervals"] == 1
    assert evidence["zero_frame_loss"] is False
    assert evidence["qualified"] is False
    assert evidence["wall_throughput_hz"]["/camera/image_raw"] == 1.01
    assert evidence["real_time_deployment_claimed"] is False


def test_sustained_cadence_probe_uses_deep_reliable_qos():
    """Prevent local probe scheduling loss from failing a complete recording."""
    runner = load_module(ROOT / "localization_tools/run_trials.py", "probe_qos_runner")
    source = inspect.getsource(runner.record_sim_duration)

    assert "QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)" in source
    assert source.count("probe_qos)") == 2
    assert "qos_profile_sensor_data" not in source


def test_paced_world_changes_only_real_time_factor(tmp_path):
    runner = load_module(ROOT / "localization_tools/run_trials.py", "paced_world_runner")
    source = ROOT / "src/simulation/worlds/static_world.sdf"
    destination = tmp_path / "static_world.sdf"
    runner.write_paced_world(source, destination, 0.1)

    original = runner.ET.parse(source)
    paced = runner.ET.parse(destination)
    assert paced.findtext(".//physics/real_time_factor") == "0.1"
    assert original.findtext(".//physics/max_step_size") == paced.findtext(
        ".//physics/max_step_size")
    assert original.find(".//world").attrib["name"] == paced.find(".//world").attrib["name"]


def test_launch_arguments_include_run_local_world_file(tmp_path):
    runner = load_module(ROOT / "localization_tools/run_trials.py", "world_arg_runner")
    arguments = runner.launch_arguments(
        {"id": "case", "world": "static_world", "seed": 1},
        world_file=tmp_path / "static_world.sdf")
    assert f"world_file:={(tmp_path / 'static_world.sdf').resolve()}" in arguments


def test_trial_runner_records_ros_and_gazebo_isolation_contract(tmp_path):
    runner = load_module(ROOT / "localization_tools/run_trials.py", "isolated_trial_runner")
    environment = runner.isolated_environment(
        "trial-a", "run-1", tmp_path / "ros_logs", process_id=1234)
    orchestration = runner.orchestration_metadata(environment)

    assert environment["GZ_PARTITION"] == "trial_trial-a_1234"
    assert 50 <= int(environment["ROS_DOMAIN_ID"]) < 200
    assert environment["EGL_PLATFORM"] == "surfaceless"
    assert environment["FASTDDS_BUILTIN_TRANSPORTS"] == "UDPv4"
    assert environment["ROS_LOG_DIR"] == str(tmp_path / "ros_logs")
    assert orchestration == {
        "gz_partition": "trial_trial-a_1234",
        "ros_domain_id": int(environment["ROS_DOMAIN_ID"]),
        "renderer": "mesa_surfaceless",
        "dds_transport": "UDPv4",
    }


def test_runner_records_ordered_parameter_bridge_shutdown():
    runner = load_module(ROOT / "localization_tools/run_trials.py", "shutdown_runner")
    assert runner.process_executable_name(os.getpid()) is not None
    source = (ROOT / "localization_tools/run_trials.py").read_text()
    assert 'orderly_child_names=("parameter_bridge",)' in source
    assert '"simulation_shutdown"' in source
    assert '"exited_before_group_shutdown"' in source


def test_clock_parser_accepts_field_and_full_message_forms():
    runner = load_module(ROOT / "localization_tools/run_trials.py", "clock_parser")
    assert runner.parse_clock_output("sec: 12\nnanosec: 250000000\n---\n") == 12.25
    assert runner.parse_clock_output(
        "clock:\n  sec: 3\n  nanosec: 500000000\n---\n") == 3.5


def test_clock_reader_retries_a_transient_cli_failure(monkeypatch):
    runner = load_module(ROOT / "localization_tools/run_trials.py", "clock_retry")
    calls = 0

    class Simulation:
        returncode = None

        @staticmethod
        def poll():
            return None

    class Result:
        stdout = "sec: 7\nnanosec: 500000000\n---\n"

    def transient(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise runner.subprocess.CalledProcessError(1, args[0])
        return Result()

    monkeypatch.setattr(runner.subprocess, "run", transient)
    assert runner.read_sim_time({}, Simulation(), timeout=2.0) == 7.5
    assert calls == 2


def test_clock_reader_retries_transient_yaml_diagnostic_noise(monkeypatch):
    runner = load_module(ROOT / "localization_tools/run_trials.py", "clock_yaml_retry")
    outputs = iter(["sec: 7\n\ttotal count change:1\n",
                    "sec: 8\nnanosec: 250000000\n---\n"])

    class Simulation:
        returncode = None

        @staticmethod
        def poll():
            return None

    class Result:
        def __init__(self, stdout):
            self.stdout = stdout

    monkeypatch.setattr(
        runner.subprocess, "run", lambda *args, **kwargs: Result(next(outputs)))
    assert runner.read_sim_time({}, Simulation(), timeout=2.0) == 8.25


def test_recording_duration_is_measured_in_simulation_time(monkeypatch):
    runner = load_module(ROOT / "localization_tools/run_trials.py", "sim_duration")
    clock = iter([10.0, 10.5, 11.25, 12.1])

    class Process:
        returncode = None

        @staticmethod
        def poll():
            return None

    monkeypatch.setattr(runner, "read_sim_time", lambda *_, **__: next(clock))
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    result = runner.record_sim_duration({}, Process(), Process(), 2.0)
    assert result["start_seconds"] == 10.0
    assert result["end_seconds"] == 12.1
    assert result["elapsed_seconds"] == pytest.approx(2.1)


def test_recording_tolerates_transient_missing_clock_sample(monkeypatch):
    runner = load_module(ROOT / "localization_tools/run_trials.py", "missing_clock_sample")
    clock = iter([10.0, TimeoutError("discovery"), 11.0, 12.1])

    class Process:
        returncode = None

        @staticmethod
        def poll():
            return None

    def read(*args, **kwargs):
        value = next(clock)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(runner, "read_sim_time", read)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    result = runner.record_sim_duration({}, Process(), Process(), 2.0)
    assert result["elapsed_seconds"] == pytest.approx(2.1)
    assert result["missed_clock_samples"] == 1


def test_recording_rejects_backward_simulation_clock(monkeypatch):
    runner = load_module(ROOT / "localization_tools/run_trials.py", "backward_clock")
    clock = iter([10.0, 10.5, 10.4])

    class Process:
        returncode = None

        @staticmethod
        def poll():
            return None

    monkeypatch.setattr(runner, "read_sim_time", lambda *_, **__: next(clock))
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="clock moved backward"):
        runner.record_sim_duration({}, Process(), Process(), 2.0)


REPLAY = importlib.import_module("localization_tools.datasets")


def make_trial(tmp_path):
    run_id = str(uuid.uuid4())
    trial = tmp_path / "trial"
    features = trial / "features"
    features.mkdir(parents=True)
    metadata = {"run_id": run_id, "trial": {"id": "static_1"}, "status": "validated",
                "topics": ["/observations"], "required_topics": ["/observations"],
                "message_counts": {"/observations": 1}, "manifest_sha256": "a",
                "world_sha256": "b", "configuration_sha256": "c",
                "calibration_sha256": "d", "optimizer": {}, "producer_versions": {}}
    (trial / "trial.json").write_text(json.dumps(metadata))
    observation = {"schema_version": 2, "record_type": "observation", "run_id": run_id,
                   "trial_id": "static_1", "timestamp": 1.0, "observation_id": "o1",
                   "landmark_id": 1, "map_version": 0}
    decision = {"schema_version": 2, "record_type": "decision_window", "run_id": run_id,
                "trial_id": "static_1", "timestamp": 1.0, "landmark_id": 1,
                "snapshot_id": 1, "map_version": 0}
    (features / "observations.jsonl").write_text(json.dumps(observation) + "\n")
    (features / "decision_windows.jsonl").write_text(json.dumps(decision) + "\n")
    trajectory = {"run_id": run_id, "trial_id": "static_1", "timestamp": 1.0,
                  "phase": "baseline", "trajectory_absolute_error": .1,
                  "estimated_pose": {}, "truth_pose": {}}
    (features / "trajectory.jsonl").write_text(json.dumps(trajectory) + "\n")
    return trial


def test_replay_is_deterministic_and_idempotent(tmp_path):
    trial = make_trial(tmp_path)
    first = REPLAY.replay(trial)[1]
    second = REPLAY.replay(trial)[1]
    assert first["feature_sha256"] == second["feature_sha256"]
    assert first["metric_sha256"] == second["metric_sha256"]
    assert first["trajectory_count"] == 1


def test_replay_allows_zero_snapshot_sentinel_across_map_versions(tmp_path):
    trial = make_trial(tmp_path)
    path = trial / "features/decision_windows.jsonl"
    rows = [json.loads(path.read_text())]
    rows[0].update(snapshot_id=0, decision_id="zero-v0")
    rows.append(dict(rows[0], timestamp=2.0, map_version=1,
                     decision_id="zero-v1"))
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    summary = REPLAY.replay(trial)[1]
    assert summary["decision_window_count"] == 2


def test_replay_rejects_duplicate_ids(tmp_path):
    trial = make_trial(tmp_path)
    path = trial / "features/observations.jsonl"
    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match="duplicate observation_id"):
        REPLAY.replay(trial)


def test_replay_rejects_incomplete_trial(tmp_path):
    trial = make_trial(tmp_path)
    metadata = json.loads((trial / "trial.json").read_text())
    metadata["status"] = "recording"
    (trial / "trial.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="incomplete"):
        REPLAY.replay(trial)
