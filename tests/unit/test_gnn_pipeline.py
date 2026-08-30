import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GNN = ROOT / "src/tools/gnn"
sys.path.insert(0, str(GNN))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


common = load(GNN / "common.py", "gnn_common")
builder = load(GNN / "build_graph_dataset.py", "gnn_dataset")
evaluator = load(GNN / "evaluate.py", "gnn_evaluator")
calibration = load(GNN / "calibrate.py", "gnn_calibration")


def feature_directory(root, name, seed, split, truth="healthy"):
    feature = root / name / "features"
    feature.mkdir(parents=True)
    decision = {
        "schema_version": 3, "decision_id": f"{name}-decision", "snapshot_id": 1,
        "map_version": 0, "landmark_id": 4, "timestamp": 1., "truth": truth,
        "world": "static_world", "condition": name.split("_copy")[0],
        "seed": seed, "split": split, "quality_score": .8, "was_detected": True,
        "innovation_mahalanobis": 3., "neighbor_inconsistency_fraction": .2,
        "candidate_pose_dispersion": .01, "landmark_covariance_diagonal": [.1] * 6}
    observation = {"landmark_id": 4, "robot_pose_index": 7, "map_version": 0}
    (feature / "decision_windows.jsonl").write_text(json.dumps(decision) + "\n")
    (feature / "observations.jsonl").write_text(json.dumps(observation) + "\n")
    return feature


def test_dataset_deduplicates_experimental_units_and_is_deterministic(tmp_path):
    feature_directory(tmp_path, "case", 1, "train")
    feature_directory(tmp_path, "case_copy", 1, "train")
    feature_directory(tmp_path, "validation", 2, "validation", "moved")
    first = builder.build([tmp_path], tmp_path / "first")
    second = builder.build([tmp_path], tmp_path / "second")
    assert first["group_count"] == 2
    assert first["cross_split_overlap_count"] == 0
    assert first["dataset_sha256"] == second["dataset_sha256"]
    assert set(first["file_sha256"]) == set(first["files"])
    payload = json.loads((tmp_path / "first" / first["files"][0]).read_text())
    assert len(payload["graphs"][0]["x"][0]) == len(common.FEATURES)
    assert len(payload["graphs"][0]["temporal_x"][0]) == 5 * len(common.FEATURES)


def test_graph_features_encode_common_mode_without_truth_leakage(tmp_path):
    feature = feature_directory(tmp_path, "case", 1, "train")
    first = json.loads((feature / "decision_windows.jsonl").read_text())
    second = dict(first, decision_id="case-second", landmark_id=5,
                  innovation_mahalanobis=3., truth="robot_fault")
    (feature / "decision_windows.jsonl").write_text(
        json.dumps(first) + "\n" + json.dumps(second) + "\n")
    manifest = builder.build([tmp_path], tmp_path / "output")
    payload = json.loads((tmp_path / "output" / manifest["files"][0]).read_text())
    graph = payload["graphs"][0]
    median_index = common.FEATURES.index("graph_median_log_residual")
    fraction_index = common.FEATURES.index("graph_high_residual_fraction")
    assert np.allclose(np.asarray(graph["x"])[:, median_index], np.log1p(3.))
    assert np.allclose(np.asarray(graph["x"])[:, fraction_index], 0.)


def test_derived_and_temporal_features_keep_fixed_width_across_snapshots(tmp_path):
    feature = feature_directory(tmp_path, "case", 1, "train")
    first = json.loads((feature / "decision_windows.jsonl").read_text())
    second = dict(first, decision_id="later", snapshot_id=2, timestamp=2.,
                  innovation_mahalanobis=5.)
    (feature / "decision_windows.jsonl").write_text(
        json.dumps(first) + "\n" + json.dumps(second) + "\n")
    manifest = builder.build([tmp_path], tmp_path / "output", history_size=3)
    payload = json.loads((tmp_path / "output" / manifest["files"][0]).read_text())
    assert all(len(graph["temporal_x"][0]) == 3 * len(common.FEATURES)
               for graph in payload["graphs"])


def test_future_observation_cannot_change_snapshot_topology(tmp_path):
    feature = feature_directory(tmp_path, "case", 1, "train")
    observation = json.loads((feature / "observations.jsonl").read_text())
    observation["timestamp"] = 2.
    (feature / "observations.jsonl").write_text(json.dumps(observation) + "\n")
    manifest = builder.build([tmp_path], tmp_path / "output")
    payload = json.loads((tmp_path / "output" / manifest["files"][0]).read_text())
    graph = payload["graphs"][0]
    assert graph["timestamp"] == 1.
    assert graph["pose_ids"] == []
    assert graph["observation_edges"] == []


def test_dataset_rejects_group_cross_split_leakage(tmp_path):
    feature_directory(tmp_path, "case", 1, "train")
    copied = feature_directory(tmp_path, "case_copy", 1, "test")
    row = json.loads((copied / "decision_windows.jsonl").read_text())
    row["condition"] = "case"
    (copied / "decision_windows.jsonl").write_text(json.dumps(row) + "\n")
    try:
        builder.build([tmp_path], tmp_path / "output")
    except ValueError as error:
        assert "cross-split" in str(error)
        return
    assert False, "cross-split leakage was accepted"


def test_training_rejects_packaged_test_payload(tmp_path):
    training = load(GNN / "split_guard.py", "gnn_training_guard")
    (tmp_path / "test.json").write_text(json.dumps({"split": "test", "graphs": []}))
    (tmp_path / "manifest.json").write_text(json.dumps({"files": ["test.json"]}))
    try:
        training.reject_test_payloads(tmp_path)
    except ValueError as error:
        assert "protected test" in str(error)
        return
    assert False, "training accepted a packaged test payload"


def test_metrics_emit_reliability_bins_and_include_confidence_one():
    result = evaluator.metrics([0, 0], [0, 0], np.asarray([[1., 0, 0, 0, 0],
                                                           [.8, .2, 0, 0, 0]]), [1., 2.])
    assert len(result["reliability_bins"]) == 10
    assert sum(item["count"] for item in result["reliability_bins"]) == 2
    assert result["reliability_bins"][-1]["count"] == 1


def test_vectorized_calibration_statistics_match_full_report():
    truth = np.asarray([0, 0, 1, 2, 3, 4])
    logits = np.eye(len(common.CLASSES))[truth] * 2. + .1
    bias = np.asarray([0., .2, -.1, .1, 0.])
    fast = calibration.selection_statistics(truth, logits, bias, 1.3)
    full = calibration.summary(truth, logits, bias, 1.3)
    assert np.isclose(fast["accuracy"], full["accuracy"])
    assert np.isclose(fast["macro_f1"], full["macro_f1"])
    assert np.isclose(fast["ece"], full["expected_calibration_error"])


def test_dataset_can_create_group_safe_five_class_validation(tmp_path):
    for label, truth in enumerate(common.CLASSES):
        feature_directory(tmp_path, f"case_{label}", label + 10, "train", truth)
    feature_directory(tmp_path, "original_validation", 99, "validation", "healthy")
    manifest = builder.build(
        [tmp_path], tmp_path / "output", validation_minimum_per_class=1)
    support = {label: 0 for label in range(len(common.CLASSES))}
    for name in manifest["files"]:
        payload = json.loads((tmp_path / "output" / name).read_text())
        if payload["split"] != "validation":
            continue
        for graph in payload["graphs"]:
            for label in graph["labels"]:
                support[label] += 1
    assert all(value >= 1 for value in support.values())
    assert manifest["validation_groups_moved_from_train"]
    assert manifest["cross_split_overlap_count"] == 0


def test_dataset_quality_gate_rejects_unapplied_expected_event(tmp_path):
    feature = feature_directory(tmp_path, "failed_fault", 17, "train", "healthy")
    row = json.loads((feature / "decision_windows.jsonl").read_text())
    row.update({"event_expected": True, "event_applied": False})
    (feature / "decision_windows.jsonl").write_text(json.dumps(row) + "\n")
    manifest = builder.build([tmp_path], tmp_path / "output",
                             require_event_coverage=True)
    assert manifest["group_count"] == 0
    assert manifest["quality_gate"]["rejected_source_count"] == 1
    assert manifest["quality_gate"]["rejected_sources"][0]["reason"] == (
        "incomplete_event_coverage")


def test_dataset_uses_only_hash_verified_curated_runs(tmp_path):
    accepted = feature_directory(tmp_path, "accepted", 17, "train")
    feature_directory(tmp_path, "rejected", 18, "train")
    hashes = {f"features/{name}": __import__("hashlib").sha256(
        (accepted / name).read_bytes()).hexdigest()
              for name in ("decision_windows.jsonl", "observations.jsonl")}
    curation = tmp_path / "curation.json"
    curation.write_text(json.dumps({"accepted": [{
        "artifact_directory": str(accepted.parent), "artifact_sha256": hashes}]}))
    manifest = builder.build([tmp_path], tmp_path / "output",
                             curation_manifest=curation)
    assert manifest["group_count"] == 1


def test_numpy_exported_mlp_is_finite_and_normalized(tmp_path):
    hidden = 3
    artifact = {
        "schema_version": 1, "model_id": "test", "architecture": "mlp",
        "history_size": 1, "classes": common.CLASSES, "features": common.FEATURES,
        "normalization": {"mean": [0.] * len(common.FEATURES),
                          "scale": [1.] * len(common.FEATURES)},
        "weights": {
            "input.weight": np.ones((hidden, len(common.FEATURES))).tolist(),
            "input.bias": [0.] * hidden,
            "output.weight": np.ones((len(common.CLASSES), hidden)).tolist(),
            "output.bias": [0.] * len(common.CLASSES)}}
    path = tmp_path / "model.json"
    path.write_text(json.dumps(artifact))
    probabilities = common.NumpyGraphModel(path).predict(
        np.ones((2, len(common.FEATURES))), np.eye(2))
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(1), 1.)


def test_exported_model_applies_validation_decision_bias(tmp_path):
    hidden = 2
    artifact = {
        "schema_version": 1, "model_id": "calibrated", "architecture": "mlp",
        "history_size": 1, "classes": common.CLASSES, "features": common.FEATURES,
        "normalization": {"mean": [0.] * len(common.FEATURES),
                          "scale": [1.] * len(common.FEATURES)},
        "calibration": {"decision_bias": [0., 0., 3., 0., 0.]},
        "weights": {
            "input.weight": np.zeros((hidden, len(common.FEATURES))).tolist(),
            "input.bias": [0.] * hidden,
            "output.weight": np.zeros((len(common.CLASSES), hidden)).tolist(),
            "output.bias": [0.] * len(common.CLASSES)}}
    path = tmp_path / "model.json"
    path.write_text(json.dumps(artifact))
    probabilities = common.NumpyGraphModel(path).predict(
        np.zeros((1, len(common.FEATURES))), np.eye(1))
    assert probabilities.argmax(1).tolist() == [common.CLASSES.index("robot_fault")]
    assert np.allclose(probabilities.sum(1), 1.)


def test_launch_contract_keeps_bayesian_default_and_disables_gnn_repairs():
    source = (ROOT / "src/bringup/launch/repair_pipeline.launch.py").read_text()
    assert "health_detector', default_value='bayesian'" in source
    assert "choices=['bayesian', 'shadow', 'gnn']" in source
    assert "executable='gnn_health_node.py'" in source
    assert "'health_detector'), \"' != 'gnn'\"" in source
    learned = (ROOT / "src/mapping/src/gnn_health_node.py").read_text()
    assert "RepairProposal" not in learned
    assert "create_publisher(LandmarkHealth, \"gnn_landmark_health\"" in learned


def test_live_and_offline_common_mode_feature_contracts_match():
    learned = (ROOT / "src/mapping/src/gnn_health_node.py").read_text()
    for feature in common.DERIVED_FEATURES:
        assert f'"{feature}"' in learned
    assert "self.base_history" in learned
    assert "graph_residuals" in learned
