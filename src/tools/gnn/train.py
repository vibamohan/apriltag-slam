#!/usr/bin/env python3
"""Train MLP, static GraphSAGE, and temporal GraphSAGE landmark classifiers."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from common import CLASSES, FEATURES
from split_guard import reject_test_payloads


class HealthModel(keras.Model):
    def __init__(self, architecture, input_size, hidden_size=64, dropout=.2):
        super().__init__()
        self.architecture = architecture
        graph = architecture != "mlp"
        global_graph = architecture == "temporal_graphsage_global"
        
        # Define layers using TensorFlow/Keras
        self.input_layer = layers.Dense(
            hidden_size, 
            activation='relu',
            input_shape=(input_size * (3 if global_graph else 2 if graph else 1),)
        )
        self.message_layer = layers.Dense(
            hidden_size, 
            activation='relu'
        ) if graph else None
        self.output_layer = layers.Dense(len(CLASSES))
        self.dropout = layers.Dropout(dropout)

    @staticmethod
    def aggregate(x, adjacency):
        # Using TensorFlow operations for aggregation
        return tf.matmul(adjacency, x) / tf.maximum(tf.reduce_sum(adjacency, axis=1, keepdims=True), 1.)

    def call(self, x, adjacency, training=None):
        if self.architecture == "mlp":
            hidden = self.input_layer(x)
        else:
            inputs = [x, self.aggregate(x, adjacency)]
            if self.architecture == "temporal_graphsage_global":
                inputs.append(tf.reduce_mean(x, axis=0, keepdims=True))
            hidden = self.input_layer(tf.concat(inputs, axis=1))
            neighbor = self.aggregate(hidden, adjacency)
            messages = [hidden, neighbor]
            if self.architecture == "temporal_graphsage_global":
                messages.append(tf.reduce_mean(hidden, axis=0, keepdims=True))
            hidden = self.message_layer(tf.concat(messages, axis=1))
        return self.output_layer(self.dropout(hidden, training=training))


def load_graphs(dataset, split, max_graphs_per_run=0):
    manifest = json.loads((dataset / "manifest.json").read_text())
    graphs = []
    for name in manifest["files"]:
        payload = json.loads((dataset / name).read_text())
        if payload["split"] == split:
            selected = payload["graphs"]
            if max_graphs_per_run and len(selected) > max_graphs_per_run:
                indices = np.linspace(0, len(selected) - 1, max_graphs_per_run,
                                      dtype=int)
                selected = [selected[index] for index in indices]
            for graph in selected:
                graph = dict(graph)
                graph["_run_id"] = name
                graphs.append(graph)
    return manifest, graphs


def tensors(graph, architecture, mean, scale):
    key = "temporal_x" if architecture.startswith("temporal_graphsage") else "x"
    x = np.asarray(graph[key], dtype=np.float32)
    repeat = x.shape[1] // len(mean)
    x = (x - np.tile(mean, repeat)) / np.tile(scale, repeat)
    return (x, np.array(graph["adjacency"], dtype=np.float32),
            np.array(graph["labels"], dtype=np.int64))


def score(model, graphs, architecture, mean, scale):
    model.eval()
    correct = Counter()
    total = Counter()
    predicted = Counter()
    losses = []
    
    # TensorFlow models don't have eval() method like PyTorch, but we can use tf.keras.utils.set_keras_backend
    with tf.GradientTape() as tape:
        for graph in graphs:
            x, adjacency, labels = tensors(graph, architecture, mean, scale)
            logits = model(x, adjacency, training=False)  # Set training=False for inference
            loss = keras.losses.sparse_categorical_crossentropy(labels, logits)
            losses.append(float(tf.reduce_mean(loss)))
            predictions = tf.argmax(logits, axis=1)
            
            for truth, prediction in zip(labels.tolist(), predictions.numpy()):
                total[truth] += 1
                predicted[prediction] += 1
                correct[truth] += int(truth == prediction)
    
    recalls = [correct[index] / total[index] for index in range(len(CLASSES)) if total[index]]
    f1s = []
    for index in range(len(CLASSES)):
        if not total[index]:
            continue
        precision = correct[index] / predicted[index] if predicted[index] else 0.
        recall = correct[index] / total[index]
        f1s.append(2 * precision * recall / (precision + recall)
                   if precision + recall else 0.)
    per_class_recall = {CLASSES[index]: (correct[index] / total[index]
                                         if total[index] else None)
                        for index in range(len(CLASSES))}
    return {"loss": float(np.mean(losses)) if losses else None,
            "macro_recall": float(np.mean(recalls)) if recalls else 0.,
            "macro_f1": float(np.mean(f1s)) if f1s else 0.,
            "per_class_recall": per_class_recall,
            "support": {CLASSES[i]: total[i] for i in range(len(CLASSES))}}


def export(model, manifest, architecture, output, hidden_size, training_parameters=None):
    # Extract weights from TensorFlow model
    weights = {}
    for layer in model.layers:
        if hasattr(layer, 'get_weights') and len(layer.get_weights()) > 0:
            weight_names = [f"{layer.name}.{i}" for i in range(len(layer.get_weights()))]
            weight_values = layer.get_weights()
            for name, value in zip(weight_names, weight_values):
                weights[name] = value.tolist()
    
    artifact = {
        "schema_version": 1, "model_id": f"{architecture}_{manifest['dataset_sha256'][:12]}",
        "architecture": architecture, "history_size": manifest["history_size"],
        "hidden_size": hidden_size, "classes": CLASSES, "features": FEATURES,
        "dataset_sha256": manifest["dataset_sha256"],
        "normalization": manifest["normalization"],
        "training_parameters": training_parameters or {},
        "weights": weights
    }
    output.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    return artifact


def train(dataset, architecture, output, seed=7, epochs=100, patience=12, hidden_size=64,
          learning_rate=1e-3, focal_gamma=0., class_weight_power=1.,
          class_multipliers=None, max_graphs_per_run=200, dropout=.2):
    reject_test_payloads(dataset)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    
    manifest, training = load_graphs(dataset, "train", max_graphs_per_run)
    _, validation = load_graphs(dataset, "validation")
    if not training or not validation:
        raise ValueError("training and validation graph splits are required")
    mean = np.asarray(manifest["normalization"]["mean"], dtype=np.float32)
    scale = np.asarray(manifest["normalization"]["scale"], dtype=np.float32)
    input_size = len(FEATURES) * (manifest["history_size"]
                                  if architecture.startswith("temporal_graphsage") else 1)
    
    # Create model with TensorFlow/Keras
    model = HealthModel(architecture, input_size, hidden_size, dropout)
    
    # Compile the model for training
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate, weight_decay=1e-4)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Count independent run support, not correlated windows or graph nodes.
    counts = Counter(label for run in {graph["_run_id"] for graph in training}
                     for label in set(label for graph in training
                                      if graph["_run_id"] == run for label in graph["labels"]))
    multipliers = class_multipliers or [1.] * len(CLASSES)
    if len(multipliers) != len(CLASSES) or any(value <= 0 for value in multipliers):
        raise ValueError("class_multipliers must contain five positive values")
    weights = np.array([
        (sum(counts.values()) / max(1, len(CLASSES) * counts[index])) ** class_weight_power
        * multipliers[index] for index in range(len(CLASSES))], dtype=np.float32)
    
    best, best_state, stale, history = None, None, 0, []
    
    # Prepare validation data once for efficiency
    val_x = []
    val_adjacency = []
    val_labels = []
    for graph in validation:
        x, adjacency, labels = tensors(graph, architecture, mean, scale)
        val_x.append(x)
        val_adjacency.append(adjacency)
        val_labels.append(labels)
    
    # Training loop with TensorFlow
    for epoch in range(epochs):
        model.train()
        random.shuffle(training)
        losses = []
        
        # Process batch
        batch_size = 32  
        for i in range(0, len(training), batch_size):
            batch = training[i:i + batch_size]
            batch_x = []
            batch_adjacency = []
            batch_labels = []
            
            for graph in batch:
                x, adjacency, labels = tensors(graph, architecture, mean, scale)
                batch_x.append(x)
                batch_adjacency.append(adjacency)
                batch_labels.append(labels)
            
            # Convert to tensors using TensorFlow
            batch_x = tf.constant(np.array(batch_x), dtype=tf.float32)
            batch_adjacency = tf.constant(np.array(batch_adjacency), dtype=tf.float32)
            batch_labels = tf.constant(np.array(batch_labels), dtype=tf.int64)
            
            with tf.GradientTape() as tape:
                logits = model(batch_x, batch_adjacency, training=True)
                loss = tf.keras.losses.sparse_categorical_crossentropy(batch_labels, logits)
                if focal_gamma:
                    # Apply focal loss
                    probs = tf.nn.softmax(logits)
                    focal_weights = tf.pow(1. - tf.reduce_max(probs, axis=1), focal_gamma)
                    loss = focal_weights * loss
                
                loss = tf.reduce_mean(loss)
            
            gradients = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))
            losses.append(float(loss))
        
        # Evaluation
        validation_score = score(model, validation, architecture, mean, scale)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        **validation_score})
        
        supported_recalls = [value for value in
                             validation_score["per_class_recall"].values()
                             if value is not None]
        healthy_recall = validation_score["per_class_recall"]["healthy"] or 0.
        feasible = healthy_recall >= .90 and min(supported_recalls, default=0.) >= .40
        selection_key = (feasible, min(supported_recalls, default=0.),
                         validation_score["macro_f1"])
        if best is None or selection_key > best:
            best = selection_key
            best_state = model.get_weights()  # TensorFlow equivalent of state_dict()
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    
    # Set the best weights
    model.set_weights(best_state)  # TensorFlow equivalent of load_state_dict
    
    output.mkdir(parents=True, exist_ok=True)
    
    # Save checkpoint (equivalent to torch.save)
    checkpoint_path = output / "checkpoint.pt"
    model.save_weights(str(checkpoint_path))
    
    artifact = export(model, manifest, architecture, output / "model.json", hidden_size, {
        "seed": seed, "epochs_requested": epochs, "patience": patience,
        "learning_rate": learning_rate, "focal_gamma": focal_gamma,
        "class_weight_power": class_weight_power,
        "dropout": dropout,
        "class_multipliers": multipliers,
        "max_graphs_per_run": max_graphs_per_run,
        "selection_metric": "validation_constraints_then_min_recall_then_macro_f1"
    })
    (output / "training_history.json").write_text(json.dumps(history, indent=2) + "\n")
    return artifact


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--architecture", choices=["mlp", "graphsage", "temporal_graphsage",
                                                    "temporal_graphsage_global"],
                        required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--focal-gamma", type=float, default=0.)
    parser.add_argument("--class-weight-power", type=float, default=1.)
    parser.add_argument("--dropout", type=float, default=.2)
    parser.add_argument("--class-multipliers", type=float, nargs=5,
                        default=[1., 1., 1., 1., 1.],
                        metavar=("HEALTHY", "MOVED", "ROBOT_FAULT", "MISSING", "OCCLUDED"))
    parser.add_argument("--max-graphs-per-run", type=int, default=200)
    args = parser.parse_args()
    train(args.dataset, args.architecture, args.output, args.seed, args.epochs,
          hidden_size=args.hidden_size, learning_rate=args.learning_rate,
          focal_gamma=args.focal_gamma, class_weight_power=args.class_weight_power,
          class_multipliers=args.class_multipliers,
          max_graphs_per_run=args.max_graphs_per_run, dropout=args.dropout)


if __name__ == "__main__":
    main()
