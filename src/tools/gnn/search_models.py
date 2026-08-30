#!/usr/bin/env python3
"""Resume-safe train/validation-only search for the three neural model families."""

import argparse
import itertools
import json
from pathlib import Path

from build_graph_dataset import build
from calibrate import calibrate
from train import train


ARCHITECTURES = ("mlp", "graphsage", "temporal_graphsage_global")


def key(report):
    recalls = [item["recall"] for item in report["per_class"].values()
               if item["recall"] is not None]
    feasible = (report["per_class"]["healthy"]["recall"] >= .90 and
                min(recalls, default=0.) >= .40 and
                report["expected_calibration_error"] <= .10)
    return feasible, min(recalls, default=0.), report["macro_f1"], report["accuracy"]


def search(inputs, curation, output, seeds=(7, 17, 29), histories=(3, 5, 10),
           widths=(64, 128), dropouts=(.1, .2, .3, .4),
           class_powers=(.3, .5, .7), focal_gammas=(0., 1., 2.),
           epochs=100, max_graphs_per_run=200):
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for history in histories:
        dataset = output / "datasets" / f"history_{history}"
        if not (dataset / "manifest.json").exists():
            build(inputs, dataset, history_size=history, fitting_only=True,
                  require_event_coverage=True, curation_manifest=curation)
        grid = itertools.product(ARCHITECTURES, seeds, widths, dropouts,
                                 class_powers, focal_gammas)
        for architecture, seed, width, dropout, power, focal in grid:
            identifier = (f"h{history}_{architecture}_s{seed}_w{width}_d{dropout:g}_"
                          f"cw{power:g}_f{focal:g}")
            directory = output / "candidates" / identifier
            calibrated = directory / "calibrated_model.json"
            result_path = directory / "validation.json"
            try:
                if not calibrated.exists():
                    train(dataset, architecture, directory, seed=seed, epochs=epochs,
                          hidden_size=width, focal_gamma=focal,
                          class_weight_power=power, max_graphs_per_run=max_graphs_per_run,
                          dropout=dropout)
                    report = calibrate(
                        dataset, directory / "model.json", calibrated,
                        minimum_accuracy=.80, minimum_healthy_recall=.90,
                        minimum_class_recall=.40, maximum_ece=.10)
                    result_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
                else:
                    report = json.loads(result_path.read_text())
                results.append({"id": identifier, "architecture": architecture,
                                "status": "complete",
                                "model": str(calibrated.resolve()), "validation": report})
            except (ValueError, RuntimeError) as error:
                results.append({"id": identifier, "architecture": architecture,
                                "status": "rejected",
                                "reason": str(error)})
            (output / "search_state.json").write_text(json.dumps(
                {"schema_version": 1, "candidate_count": len(results), "results": results},
                indent=2, sort_keys=True) + "\n")
    selected = {}
    for architecture in ARCHITECTURES:
        eligible = [item for item in results if item["status"] == "complete" and
                    item["architecture"] == architecture]
        if eligible:
            selected[architecture] = max(eligible, key=lambda item: key(item["validation"]))
    summary = {"schema_version": 1, "selection":
               "constraints_then_minimum_class_recall_then_macro_f1_then_accuracy",
               "selected": selected, "candidate_count": len(results)}
    (output / "selected_models.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--curation-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-graphs-per-run", type=int, default=200)
    args = parser.parse_args()
    print(json.dumps(search(args.inputs, args.curation_manifest, args.output,
                            epochs=args.epochs,
                            max_graphs_per_run=args.max_graphs_per_run), indent=2))


if __name__ == "__main__":
    main()
