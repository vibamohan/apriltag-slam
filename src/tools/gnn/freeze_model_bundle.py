#!/usr/bin/env python3
"""Freeze selected development models and emit manuscript-ready evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(selection, bayesian, output):
    if output.exists():
        raise FileExistsError(f"refusing to overwrite frozen model bundle: {output}")
    selected = json.loads(selection.read_text()).get("selected", {})
    required = ("mlp", "graphsage", "temporal_graphsage_global")
    if any(name not in selected for name in required):
        raise ValueError("selection does not contain all three neural model families")
    output.mkdir(parents=True)
    models, rows = {}, []
    for name in required:
        source = Path(selected[name]["model"])
        target = output / f"{name}.json"
        shutil.copy2(source, target)
        validation = selected[name]["validation"]
        models[name] = {"file": target.name, "sha256": digest(target),
                        "validation": validation}
        rows.append((name, validation))
    bayesian_target = output / "bayesian.json"
    shutil.copy2(bayesian, bayesian_target)
    bayesian_payload = json.loads(bayesian_target.read_text())
    models["bayesian"] = {"file": bayesian_target.name,
                          "sha256": digest(bayesian_target),
                          "validation": bayesian_payload["validation"]}
    manifest = {"schema_version": 1, "selection_split": "validation",
                "protected_test_evaluated": False, "models": models}
    (output / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    lines = [r"\begin{tabular}{lrrr}", r"Model & Accuracy & Macro F1 & ECE \\",
             r"\hline"]
    for name, item in models.items():
        report = item["validation"]
        lines.append(f"{name.replace('_', ' ')} & {report['accuracy']:.3f} & "
                     f"{report['macro_f1']:.3f} & "
                     f"{report.get('expected_calibration_error', float('nan')):.3f} \\")
    lines.append(r"\end{tabular}")
    (output / "model_validation_table.tex").write_text("\n".join(lines) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("selection", type=Path)
    parser.add_argument("bayesian", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(freeze(args.selection, args.bayesian, args.output), indent=2))


if __name__ == "__main__":
    main()
