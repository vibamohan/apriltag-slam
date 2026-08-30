#!/usr/bin/env python3
"""End-to-end development-only training, selection, diagnostics, and freezing."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from build_graph_dataset import build
from diagnose_worlds import diagnose
from freeze_model_bundle import freeze
from search_models import search

HERE = Path(__file__).resolve().parent


def run(inputs, curation, output, epochs=100):
    curation_payload = json.loads(curation.read_text())
    if not curation_payload.get("accepted"):
        raise ValueError("training requires at least one curated accepted run")
    neural = output / "neural_search"
    selection = search(inputs, curation, neural, epochs=epochs)
    bayesian_dataset = output / "bayesian_dataset_h5"
    if not (bayesian_dataset / "manifest.json").exists():
        build(inputs, bayesian_dataset, history_size=5, fitting_only=True,
              require_event_coverage=True, curation_manifest=curation)
    bayesian = output / "bayesian_candidate.json"
    subprocess.run([sys.executable, str(HERE / "tune_bayesian.py"),
                    str(bayesian_dataset), str(bayesian_dataset),
                    "--output", str(bayesian)], check=True)
    frozen = output / "frozen_models"
    manifest = freeze(neural / "selected_models.json", bayesian, frozen)
    diagnostics = output / "world_diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    for name, item in selection["selected"].items():
        model = Path(item["model"])
        dataset = neural / "datasets" / f"history_{json.loads(model.read_text())['history_size']}"
        report = diagnose(dataset, model)
        (diagnostics / f"{name}.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--curation-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(run(args.inputs, args.curation_manifest, args.output,
                         args.epochs), indent=2))


if __name__ == "__main__":
    main()
