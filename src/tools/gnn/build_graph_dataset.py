#!/usr/bin/env python3
"""Build deterministic, leakage-audited SLAM graph snapshots from saved features."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

from common import CLASSES, FEATURES, derived_features, row_features


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def canonical_group(row):
    return (str(row.get("world")), str(row.get("condition")), int(row["seed"]))


def graph_records(feature_dir, history_size=5):
    decisions = jsonl(feature_dir / "decision_windows.jsonl")
    observations = sorted(jsonl(feature_dir / "observations.jsonl"),
                          key=lambda row: float(row.get("timestamp", 0.)))
    poses = defaultdict(lambda: defaultdict(set))
    snapshots = defaultdict(list)
    for row in decisions:
        if row.get("truth") not in CLASSES or int(row.get("schema_version", 0)) < 3:
            continue
        snapshots[(int(row.get("map_version", 0)), int(row["snapshot_id"]))].append(row)
    history = defaultdict(lambda: deque(maxlen=history_size))
    base_history = defaultdict(lambda: deque(maxlen=max(5, history_size)))
    records = []
    observation_index = 0
    ordered = sorted(snapshots.items(), key=lambda item: min(
        float(row["timestamp"]) for row in item[1]))
    for (map_version, snapshot), rows in ordered:
        snapshot_time = min(float(row["timestamp"]) for row in rows)
        while (observation_index < len(observations) and
               float(observations[observation_index].get("timestamp", 0.)) <= snapshot_time):
            observation = observations[observation_index]
            pose = observation.get("robot_pose_index")
            if pose is not None:
                poses[int(observation.get("map_version", 0))][
                    int(observation["landmark_id"])].add(int(pose))
            observation_index += 1
        rows.sort(key=lambda row: int(row["landmark_id"]))
        ids = [int(row["landmark_id"]) for row in rows]
        base_x = np.stack([row_features(row) for row in rows])
        x = np.stack([np.concatenate((vector, derived_features(
            vector, base_history[(map_version, landmark_id)], base_x)))
            for landmark_id, vector in zip(ids, base_x)])
        temporal = []
        for landmark_id, vector in zip(ids, x):
            previous = list(history[(map_version, landmark_id)])
            padding = ([previous[0]] * (history_size - 1 - len(previous)) if previous else
                       [vector] * (history_size - 1))
            temporal.append(np.concatenate((padding + previous + [vector])[-history_size:]))
            history[(map_version, landmark_id)].append(vector)
            base_history[(map_version, landmark_id)].append(
                base_x[ids.index(landmark_id)])
        adjacency = np.eye(len(ids), dtype=np.float32)
        for i, first in enumerate(ids):
            for j, second in enumerate(ids):
                if i != j and poses[map_version][first] & poses[map_version][second]:
                    adjacency[i, j] = 1.0
        pose_ids = sorted({pose for landmark_id in ids for pose in poses[map_version][landmark_id]})
        pose_lookup = {pose: index for index, pose in enumerate(pose_ids)}
        observation_edges = [[pose_lookup[pose], landmark_index]
                             for landmark_index, landmark_id in enumerate(ids)
                             for pose in sorted(poses[map_version][landmark_id])]
        records.append({
            "snapshot_id": snapshot, "map_version": map_version, "landmark_ids": ids,
            "pose_ids": pose_ids, "observation_edges": observation_edges,
            "x": x.tolist(), "temporal_x": np.asarray(temporal).tolist(),
            "adjacency": adjacency.tolist(),
            "labels": [CLASSES.index(row["truth"]) for row in rows],
            "bayesian_labels": [CLASSES.index(row["prediction"])
                                if row.get("prediction") in CLASSES else None for row in rows],
            "timestamp": snapshot_time})
    return records, decisions[0] if decisions else None


def build(inputs, output, history_size=5, validation_minimum_per_class=0,
          fitting_only=False, require_event_coverage=False, curation_manifest=None):
    curated = None
    if curation_manifest:
        curation = json.loads(Path(curation_manifest).read_text())
        curated = {str(Path(item["artifact_directory"]).resolve() / "features"):
                   item.get("artifact_sha256", {}) for item in curation["accepted"]}
        if not curated:
            raise ValueError("curation manifest contains no accepted runs")
    candidates = sorted({path.parent for root in inputs for path in Path(root).glob(
        "**/features/decision_windows.jsonl")
                         if curated is None or str(path.parent.resolve()) in curated})
    selected, seen, rejected = [], set(), []
    split_groups = defaultdict(set)
    for feature_dir in candidates:
        if not (feature_dir / "observations.jsonl").exists():
            continue
        decisions = jsonl(feature_dir / "decision_windows.jsonl")
        if curated is not None:
            expected = curated[str(feature_dir.resolve())]
            for relative in ("features/decision_windows.jsonl",
                             "features/observations.jsonl"):
                path = feature_dir / Path(relative).name
                if expected.get(relative) != hashlib.sha256(path.read_bytes()).hexdigest():
                    raise ValueError(f"curated artifact hash mismatch: {path}")
        if not decisions:
            continue
        first = decisions[0]
        if require_event_coverage and any(row.get("event_expected") for row in decisions):
            event_rows = [row for row in decisions if row.get("event_applied")]
            minority_rows = [row for row in event_rows if row.get("truth") != "healthy"]
            if not event_rows or not minority_rows:
                rejected.append({"source": str(feature_dir.resolve()),
                                 "reason": "incomplete_event_coverage",
                                 "event_rows": len(event_rows),
                                 "minority_rows": len(minority_rows)})
                continue
        group = canonical_group(first)
        split = first.get("split", "unassigned")
        if fitting_only and split not in ("train", "validation"):
            continue
        split_groups[group].add(split)
        identities = sorted((row.get("decision_id"), row.get("truth")) for row in decisions)
        signature = hashlib.sha256(json.dumps(
            [group, identities], separators=(",", ":")).encode()).hexdigest()
        # A seed/condition/world is one experimental unit. Repeated executions
        # are not independent training evidence, even when DDS timing gives
        # their individual decision identities different timestamps.
        if group in seen:
            continue
        seen.add(group)
        selected.append((feature_dir, group, split, signature))
    overlap = {group: values for group, values in split_groups.items() if len(values) > 1}
    if overlap:
        raise ValueError(f"cross-split group leakage: {overlap}")
    output.mkdir(parents=True, exist_ok=True)
    counts, graph_counts = Counter(), Counter()
    files = []
    for index, (feature_dir, group, split, signature) in enumerate(selected):
        graphs, _ = graph_records(feature_dir, history_size)
        if not graphs:
            continue
        for graph in graphs:
            counts.update(CLASSES[label] for label in graph["labels"])
        graph_counts[split] += len(graphs)
        name = f"{split}_{index:04d}_{signature[:12]}.json"
        payload = {"schema_version": 1, "group": group, "split": split,
                   "source": str(feature_dir.resolve()), "source_signature": signature,
                   "graphs": graphs}
        (output / name).write_text(json.dumps(payload, separators=(",", ":")))
        files.append(name)
    moved_groups = []
    if validation_minimum_per_class:
        payloads = {name: json.loads((output / name).read_text()) for name in files}
        validation_counts = Counter(
            label for payload in payloads.values() if payload["split"] == "validation"
            for graph in payload["graphs"] for label in graph["labels"])
        candidates = {name: Counter(label for graph in payload["graphs"]
                                    for label in graph["labels"])
                      for name, payload in payloads.items() if payload["split"] == "train"}
        while any(validation_counts[index] < validation_minimum_per_class
                  for index in range(len(CLASSES))):
            deficits = {index: max(0, validation_minimum_per_class - validation_counts[index])
                        for index in range(len(CLASSES))}
            ranked = []
            for name, counts_for_group in candidates.items():
                score = sum(min(counts_for_group[index], deficit) / deficit
                            for index, deficit in deficits.items() if deficit)
                ranked.append((score, name))
            score, selected_name = max(ranked, default=(0., ""))
            if score <= 0.:
                raise ValueError(
                    f"cannot provide {validation_minimum_per_class} validation samples "
                    f"for every class; counts={dict(validation_counts)}")
            payload = payloads[selected_name]
            payload["source_split"] = "train"
            payload["split"] = "validation"
            (output / selected_name).write_text(json.dumps(payload, separators=(",", ":")))
            validation_counts.update(candidates.pop(selected_name))
            moved_groups.append(payload["group"])
        graph_counts = Counter()
        for payload in payloads.values():
            graph_counts[payload["split"]] += len(payload["graphs"])
    training = []
    for name in files:
        payload = json.loads((output / name).read_text())
        if payload["split"] == "train":
            training.extend(np.asarray(graph["x"], dtype=np.float64)
                            for graph in payload["graphs"])
    matrix = np.concatenate(training) if training else np.zeros((1, len(FEATURES)))
    file_hashes = {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                   for name in files}
    manifest = {"schema_version": 1, "history_size": history_size, "classes": CLASSES,
                "features": FEATURES, "files": files, "group_count": len(files),
                "file_sha256": file_hashes,
                "graph_counts": dict(graph_counts), "class_counts": dict(counts),
                "cross_split_overlap_count": 0,
                "validation_minimum_per_class": validation_minimum_per_class,
                "validation_groups_moved_from_train": moved_groups,
                "quality_gate": {"require_event_coverage": require_event_coverage,
                                 "curation_manifest": (str(Path(curation_manifest).resolve())
                                                       if curation_manifest else None),
                                 "curation_manifest_sha256": (
                                     hashlib.sha256(Path(curation_manifest).read_bytes()).hexdigest()
                                     if curation_manifest else None),
                                 "rejected_source_count": len(rejected),
                                 "rejected_sources": rejected},
                "normalization": {"mean": matrix.mean(0).tolist(),
                                  "scale": np.maximum(matrix.std(0), 1e-6).tolist()}}
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["dataset_sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
    (output / "manifest.json").write_text(json.dumps(
        manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--history-size", type=int, default=5)
    parser.add_argument("--validation-minimum-per-class", type=int, default=0)
    parser.add_argument("--fitting-only", action="store_true",
                        help="exclude test/final/unassigned payloads from fitting packages")
    parser.add_argument("--require-event-coverage", action="store_true",
                        help="reject expected-event runs without applied minority windows")
    parser.add_argument("--curation-manifest", type=Path,
                        help="use only accepted runs and verify their feature hashes")
    args = parser.parse_args()
    print(json.dumps(build(args.inputs, args.output, args.history_size,
                           args.validation_minimum_per_class,
                           args.fitting_only, args.require_event_coverage,
                           args.curation_manifest), indent=2))


if __name__ == "__main__":
    main()
