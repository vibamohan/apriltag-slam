#!/usr/bin/env python3
"""Shared, dependency-light graph-health model contract."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

CLASSES = ["healthy", "moved", "robot_fault", "missing", "occluded_or_degraded"]
BASE_FEATURES = [
    "log_innovation_mahalanobis", "quality_score", "neighbor_inconsistency_fraction",
    "log_candidate_pose_dispersion", "was_detected", "log_distinct_neighbor_count",
    "log_inconsistent_neighbor_count", "log_independent_viewpoint_count",
    "log_visibility_miss_count", "log_low_quality_observation_count", "marginal_valid",
    "log_covariance_x", "log_covariance_y", "log_covariance_z",
    "log_covariance_roll", "log_covariance_pitch", "log_covariance_yaw"]

DERIVED_FEATURES = [
    "residual_slope", "residual_acceleration", "rolling_residual_variance",
    "residual_persistence", "quality_slope", "detection_persistence",
    "graph_median_log_residual", "graph_residual_spread",
    "graph_high_residual_fraction", "graph_detection_fraction",
    "residual_from_graph_median"]
FEATURES = BASE_FEATURES + DERIVED_FEATURES


def finite(value, default=0.0):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def row_features(row):
    covariance = list(row.get("landmark_covariance_diagonal") or [])[:6]
    covariance += [0.0] * (6 - len(covariance))
    return np.asarray([
        math.log1p(max(0.0, finite(row.get("innovation_mahalanobis")))),
        finite(row.get("quality_score")), finite(row.get("neighbor_inconsistency_fraction")),
        math.log1p(max(0.0, finite(row.get("candidate_pose_dispersion")))),
        float(bool(row.get("was_detected"))),
        math.log1p(max(0.0, finite(row.get("distinct_neighbor_count")))),
        math.log1p(max(0.0, finite(row.get("inconsistent_neighbor_landmark_count")))),
        math.log1p(max(0.0, finite(row.get("independent_viewpoint_count")))),
        math.log1p(max(0.0, finite(row.get("visibility_miss_count")))),
        math.log1p(max(0.0, finite(row.get("low_quality_observation_count")))),
        float(bool(row.get("marginal_valid"))),
        *[math.log1p(max(0.0, finite(value))) for value in covariance]], dtype=np.float32)


def derived_features(vector, history, snapshot):
    """Causal temporal and graph-wide evidence; never uses truth or future rows."""
    previous = list(history)
    residuals = [item[0] for item in previous[-4:]] + [vector[0]]
    detections = [item[4] for item in previous[-4:]] + [vector[4]]
    slope = vector[0] - previous[-1][0] if previous else 0.
    prior_slope = previous[-1][0] - previous[-2][0] if len(previous) > 1 else 0.
    graph_residuals = snapshot[:, 0]
    median = float(np.median(graph_residuals))
    return np.asarray([
        slope, slope - prior_slope, float(np.var(residuals)),
        float(np.mean(np.asarray(residuals) > math.log1p(3.))),
        vector[1] - previous[-1][1] if previous else 0., float(np.mean(detections)),
        median, float(np.std(graph_residuals)),
        float(np.mean(graph_residuals > math.log1p(3.))),
        float(np.mean(snapshot[:, 4])), vector[0] - median], dtype=np.float32)


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float32)
    values = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return values / np.maximum(values.sum(axis=-1, keepdims=True), 1e-12)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class NumpyGraphModel:
    """Exact NumPy inference for exported MLP/GraphSAGE artifacts."""

    def __init__(self, artifact):
        self.artifact_path = Path(artifact)
        self.artifact = json.loads(self.artifact_path.read_text())
        if self.artifact.get("schema_version") != 1:
            raise ValueError("unsupported learned model schema")
        if self.artifact.get("classes") != CLASSES or self.artifact.get("features") != FEATURES:
            raise ValueError("learned model class/feature contract mismatch")
        self.mean = np.asarray(self.artifact["normalization"]["mean"], dtype=np.float32)
        self.scale = np.asarray(self.artifact["normalization"]["scale"], dtype=np.float32)
        self.weights = {key: np.asarray(value, dtype=np.float32)
                        for key, value in self.artifact["weights"].items()}
        self.decision_bias = np.asarray(
            self.artifact.get("calibration", {}).get("decision_bias", [0.] * len(CLASSES)),
            dtype=np.float32)
        if self.decision_bias.shape != (len(CLASSES),):
            raise ValueError("learned model decision-bias contract mismatch")
        self.temperature = float(self.artifact.get("calibration", {}).get("temperature", 1.))
        if not np.isfinite(self.temperature) or self.temperature <= 0.:
            raise ValueError("learned model calibration temperature must be positive")

    def _linear(self, x, name):
        return x @ self.weights[name + ".weight"].T + self.weights[name + ".bias"]

    def logits(self, x, adjacency=None):
        x = np.asarray(x, dtype=np.float32)
        base = len(FEATURES)
        tiled_mean = np.tile(self.mean, x.shape[1] // base)
        tiled_scale = np.tile(self.scale, x.shape[1] // base)
        x = (x - tiled_mean) / tiled_scale
        kind = self.artifact["architecture"]
        if kind == "mlp":
            hidden = np.maximum(self._linear(x, "input"), 0.0)
        else:
            adjacency = np.asarray(adjacency, dtype=np.float32)
            degree = np.maximum(adjacency.sum(1, keepdims=True), 1.0)
            neighbor = adjacency @ x / degree
            inputs = [x, neighbor]
            if kind == "temporal_graphsage_global":
                inputs.append(np.repeat(x.mean(0, keepdims=True), len(x), axis=0))
            hidden = np.maximum(self._linear(np.concatenate(inputs, 1), "input"), 0.0)
            neighbor_hidden = adjacency @ hidden / degree
            messages = [hidden, neighbor_hidden]
            if kind == "temporal_graphsage_global":
                messages.append(np.repeat(hidden.mean(0, keepdims=True), len(hidden), axis=0))
            hidden = np.maximum(self._linear(np.concatenate(messages, 1), "message"), 0.0)
        return self._linear(hidden, "output") + self.decision_bias

    def predict(self, x, adjacency=None):
        return softmax(self.logits(x, adjacency) / self.temperature)
