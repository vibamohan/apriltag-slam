#!/usr/bin/env python3
"""Dependency-light learned landmark-health inference for shadow evaluation.

The node joins graph diagnostics, observations, and visibility misses into a
fixed feature contract, maintains short temporal/graph context, evaluates a
serialized model without a heavyweight ML runtime, and publishes learned
beliefs alongside (never in place of) the safety-critical C++ estimator.
"""

import hashlib
import json
import math
import time
from collections import defaultdict, deque

import numpy as np
import rclpy
from rclpy.node import Node
from robot_interfaces.msg import GraphDiagnostic, LandmarkHealth, LandmarkObservation
from robot_interfaces.msg import LearnedLandmarkHealth, VisibilityExpectation

CLASSES = ["healthy", "moved", "robot_fault", "missing", "occluded_or_degraded"]
BASE_FEATURES = [
    "log_innovation_mahalanobis", "quality_score", "neighbor_inconsistency_fraction",
    "log_candidate_pose_dispersion", "was_detected", "log_distinct_neighbor_count",
    "log_inconsistent_neighbor_count", "log_independent_viewpoint_count",
    "log_visibility_miss_count", "log_low_quality_observation_count", "marginal_valid",
    "log_covariance_x", "log_covariance_y", "log_covariance_z",
    "log_covariance_roll", "log_covariance_pitch", "log_covariance_yaw"]
FEATURES = BASE_FEATURES + [
    "residual_slope", "residual_acceleration", "rolling_residual_variance",
    "residual_persistence", "quality_slope", "detection_persistence",
    "graph_median_log_residual", "graph_residual_spread",
    "graph_high_residual_fraction", "graph_detection_fraction",
    "residual_from_graph_median"]


def safe(value):
    """Convert malformed numeric inputs to a deterministic neutral value."""
    value = float(value)
    return value if math.isfinite(value) else 0.


class Model:
    """Validate, identify, and evaluate the frozen JSON model artifact."""
    def __init__(self, path):
        encoded = open(path, "rb").read()
        self.sha256 = hashlib.sha256(encoded).hexdigest()
        self.data = json.loads(encoded)
        if self.data.get("schema_version") != 1:
            raise ValueError("unsupported learned model schema")
        if self.data.get("classes") != CLASSES or self.data.get("features") != FEATURES:
            raise ValueError("learned model class/feature contract mismatch")
        self.mean = np.asarray(self.data["normalization"]["mean"], dtype=np.float32)
        self.scale = np.asarray(self.data["normalization"]["scale"], dtype=np.float32)
        self.weights = {key: np.asarray(value, dtype=np.float32)
                        for key, value in self.data["weights"].items()}
        self.decision_bias = np.asarray(
            self.data.get("calibration", {}).get("decision_bias", [0.] * len(CLASSES)),
            dtype=np.float32)
        if self.decision_bias.shape != (len(CLASSES),):
            raise ValueError("learned model decision-bias contract mismatch")

    def linear(self, x, name):
        return x @ self.weights[name + ".weight"].T + self.weights[name + ".bias"]

    def predict(self, x, adjacency):
        repeat = x.shape[1] // len(FEATURES)
        x = (x - np.tile(self.mean, repeat)) / np.tile(self.scale, repeat)
        if self.data["architecture"] == "mlp":
            hidden = np.maximum(self.linear(x, "input"), 0.)
        else:
            degree = np.maximum(adjacency.sum(1, keepdims=True), 1.)
            neighbor = adjacency @ x / degree
            inputs = [x, neighbor]
            if self.data["architecture"] == "temporal_graphsage_global":
                inputs.append(np.repeat(x.mean(0, keepdims=True), len(x), axis=0))
            hidden = np.maximum(self.linear(np.concatenate(inputs, 1), "input"), 0.)
            neighbor = adjacency @ hidden / degree
            messages = [hidden, neighbor]
            if self.data["architecture"] == "temporal_graphsage_global":
                messages.append(np.repeat(hidden.mean(0, keepdims=True), len(hidden), axis=0))
            hidden = np.maximum(self.linear(np.concatenate(messages, 1), "message"), 0.)
        logits = self.linear(hidden, "output") + self.decision_bias
        probabilities = np.exp(logits - logits.max(1, keepdims=True))
        return probabilities / probabilities.sum(1, keepdims=True)


class GnnHealthNode(Node):
    def __init__(self):
        super().__init__("gnn_health_node")
        path = self.declare_parameter("model_artifact", "").value
        if not path:
            raise ValueError("model_artifact is required for learned health inference")
        self.model = Model(path)
        self.history_size = int(self.model.data.get("history_size", 1))
        self.history = defaultdict(lambda: deque(maxlen=self.history_size))
        self.base_history = defaultdict(lambda: deque(maxlen=max(5, self.history_size)))
        self.raw_latest = {}
        self.latest = {}
        self.quality = defaultdict(lambda: 1.)
        self.misses = defaultdict(int)
        self.low_quality = defaultdict(int)
        self.classical = {}
        self.last_diagnostic = {}
        self.last_visibility_update = defaultdict(lambda: -1e9)
        self.health_pub = self.create_publisher(LandmarkHealth, "gnn_landmark_health", 20)
        self.audit_pub = self.create_publisher(LearnedLandmarkHealth, "gnn_health_audit", 20)
        self.create_subscription(GraphDiagnostic, "graph_diagnostics", self.diagnostic, 50)
        self.create_subscription(LandmarkObservation, "landmark_observations", self.observation, 50)
        self.create_subscription(
            VisibilityExpectation, "visibility_expectations", self.visibility, 50)
        self.create_subscription(
            LandmarkHealth, "bayesian_landmark_health", self.classical_health, 20)

    def observation(self, message):
        quality = min(1., max(0., safe(message.detection_margin) / 50.),
                      max(0., safe(message.projected_area) / 800.),
                      max(0., safe(message.visible_fraction)))
        self.quality[message.id] = quality
        self.low_quality[message.id] = self.low_quality[message.id] + 1 if quality < .5 else 0
        self.misses[message.id] = 0

    def visibility(self, message):
        if message.observation_expected:
            self.misses[message.landmark_id] += 1
            timestamp = float(message.timestamp.sec) + float(message.timestamp.nanosec) * 1e-9
            if (message.landmark_id in self.last_diagnostic and
                    timestamp - self.last_visibility_update[message.landmark_id] >= 1.):
                self.last_visibility_update[message.landmark_id] = timestamp
                self.infer(self.last_diagnostic[message.landmark_id], message.timestamp, False)

    def classical_health(self, message):
        self.classical[message.id] = int(message.state)

    def features(self, message, detected=True):
        covariance = [safe(message.landmark_covariance[i * 6 + i]) for i in range(6)]
        return np.asarray([
            math.log1p(max(0., safe(message.innovation_mahalanobis))),
            self.quality[message.landmark_id], safe(message.neighbor_inconsistency_fraction),
            math.log1p(max(0., safe(message.candidate_pose_dispersion))), float(detected),
            math.log1p(message.distinct_neighbor_count),
            math.log1p(message.inconsistent_neighbor_landmark_count),
            math.log1p(message.independent_viewpoint_count),
            math.log1p(self.misses[message.landmark_id]),
            math.log1p(self.low_quality[message.landmark_id]), float(message.marginal_valid),
            *[math.log1p(max(0., value)) for value in covariance]], dtype=np.float32)

    def temporal(self, landmark_id, vector):
        values = list(self.history[landmark_id])
        padding = ([values[0]] * (self.history_size - 1 - len(values)) if values else
                   [vector] * (self.history_size - 1))
        output = np.concatenate((padding + values + [vector])[-self.history_size:])
        self.history[landmark_id].append(vector)
        return output

    def derived(self, landmark_id, vector, snapshot):
        previous = list(self.base_history[landmark_id])
        residuals = [item[0] for item in previous[-4:]] + [vector[0]]
        detections = [item[4] for item in previous[-4:]] + [vector[4]]
        slope = vector[0] - previous[-1][0] if previous else 0.
        prior_slope = previous[-1][0] - previous[-2][0] if len(previous) > 1 else 0.
        graph_residuals = snapshot[:, 0]
        median = float(np.median(graph_residuals))
        output = np.asarray([
            slope, slope - prior_slope, float(np.var(residuals)),
            float(np.mean(np.asarray(residuals) > math.log1p(3.))),
            vector[1] - previous[-1][1] if previous else 0., float(np.mean(detections)),
            median, float(np.std(graph_residuals)),
            float(np.mean(graph_residuals > math.log1p(3.))),
            float(np.mean(snapshot[:, 4])), vector[0] - median], dtype=np.float32)
        self.base_history[landmark_id].append(vector)
        return output

    def diagnostic(self, message):
        self.last_diagnostic[message.landmark_id] = message
        self.infer(message, message.timestamp, True)

    def infer(self, message, timestamp, detected):
        started = time.perf_counter()
        base = self.features(message, detected)
        self.raw_latest[message.landmark_id] = base
        ids = [message.landmark_id] + [value for value in message.covisible_landmark_ids
                                      if value in self.raw_latest and value != message.landmark_id]
        snapshot = np.stack([self.raw_latest[value] for value in ids])
        vector = np.concatenate((base, self.derived(message.landmark_id, base, snapshot)))
        self.latest[message.landmark_id] = self.temporal(message.landmark_id, vector)
        temporal = self.model.data["architecture"].startswith("temporal_graphsage")
        x = np.stack([self.latest[value] if temporal else self.latest[value][-len(FEATURES):]
                      for value in ids])
        adjacency = np.eye(len(ids), dtype=np.float32)
        adjacency[0, :] = adjacency[:, 0] = 1.
        probabilities = self.model.predict(x, adjacency)[0]
        if not np.isfinite(probabilities).all():
            self.get_logger().error("non-finite learned posterior; dropping output")
            return
        state = int(probabilities.argmax())
        health = LandmarkHealth()
        health.schema_version = 2
        health.run_id = message.run_id
        health.id = message.landmark_id
        health.health_probability = float(probabilities[0])
        health.state = state
        health.state_probabilities = probabilities.tolist()
        health.entropy = -sum(value * math.log(max(value, 1e-12)) for value in probabilities)
        health.detection_probability = float(detected)
        health.observation_count = len(message.observation_ids)
        health.independent_viewpoint_count = message.independent_viewpoint_count
        health.transition_reason = "learned graph-health posterior"
        health.dominant_evidence = [f"model_sha256={self.model.sha256}"]
        health.source_snapshot_id = message.snapshot_id
        health.map_version = message.map_version
        health.timestamp = timestamp
        self.health_pub.publish(health)
        audit = LearnedLandmarkHealth()
        audit.schema_version = 1
        audit.run_id = message.run_id
        audit.health = health
        audit.model_id = self.model.data["model_id"]
        audit.model_sha256 = self.model.sha256
        # Lightweight online attribution is perturbation-based; the offline
        # audit tool provides full SHAP and integrated-gradients reports.
        effects = []
        repeat = x.shape[1] // len(FEATURES)
        for feature, name in enumerate(FEATURES):
            changed = x.copy()
            for offset in range(repeat):
                changed[0, offset * len(FEATURES) + feature] = self.model.mean[feature]
            effect = float(probabilities[state] -
                           self.model.predict(changed, adjacency)[0, state])
            effects.append((abs(effect), name, effect))
        strongest = sorted(effects, reverse=True)[:3]
        audit.feature_names = [item[1] for item in strongest]
        audit.feature_attributions = [item[2] for item in strongest]
        neighbor_effects = []
        for index, landmark_id in enumerate(ids[1:], start=1):
            changed = adjacency.copy()
            changed[0, index] = changed[index, 0] = 0.
            effect = float(probabilities[state] -
                           self.model.predict(x, changed)[0, state])
            neighbor_effects.append((abs(effect), landmark_id, effect))
        strongest_neighbors = sorted(neighbor_effects, reverse=True)[:3]
        audit.influential_neighbor_ids = [item[1] for item in strongest_neighbors]
        audit.neighbor_attributions = [item[2] for item in strongest_neighbors]
        audit.classical_prediction_available = message.landmark_id in self.classical
        audit.classical_agreement = self.classical.get(message.landmark_id) == state
        audit.inference_time_ms = (time.perf_counter() - started) * 1000.
        audit.timestamp = timestamp
        self.audit_pub.publish(audit)


def main():
    rclpy.init()
    node = GnnHealthNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
