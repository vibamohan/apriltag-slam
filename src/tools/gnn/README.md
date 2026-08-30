# Learned landmark-health research MVP

This directory implements an auditable shadow detector. It does not publish
repair proposals and does not bypass the existing repair transaction gates.

## Data contract

build_graph_dataset.py accepts saved experiment roots and emits one sequence
per (world, condition, seed). Repeated executions of the same experimental
unit are deduplicated, and a unit appearing in more than one split is rejected.
Only fields available online are included. Simulator truth, event timing,
absolute estimation error, and Bayesian predictions are excluded from model
features.

Each snapshot preserves explicit pose nodes and pose-to-landmark observation
edges. The small deployment model evaluates the equivalent two-hop,
pose-mediated landmark adjacency, avoiding absolute pose coordinates and
keeping exported inference dependency-free.

## Reproduction

Build the training image from the repository root:

~~~bash
docker build -f src/tools/gnn/Dockerfile -t localization-gnn .
~~~

Build data and train the three predeclared ablations:

~~~bash
python src/tools/gnn/build_graph_dataset.py results --output /data/graphs
python src/tools/gnn/train.py /data/graphs --architecture mlp --output /models/mlp
python src/tools/gnn/train.py /data/graphs --architecture graphsage --output /models/graphsage
python src/tools/gnn/train.py /data/graphs --architecture temporal_graphsage --output /models/temporal
python src/tools/gnn/calibrate.py /data/graphs /models/temporal/model.json \
  --minimum-accuracy 0.80 --output /models/temporal-calibrated/model.json
python src/tools/gnn/verify_parity.py /data/graphs /models/mlp /models/graphsage /models/temporal
python src/tools/gnn/evaluate.py /data/graphs /models/*/model.json --output /reports/comparison.json
python src/tools/gnn/explain.py /data/graphs /models/temporal/model.json --output /reports/explanations.jsonl
python src/tools/gnn/visualize.py /reports/comparison.json /reports/explanations.jsonl \
  --output /reports/figures
~~~

`explain.py` uses model-agnostic Kernel SHAP for landmark feature
contributions and integrated gradients for co-visible landmark influence. The
visualizer writes PNG and PDF confusion matrices, global and local SHAP bar
plots, and a landmark influence graph. Detailed figures prefer a moved or
robot-fault example with recorded graph neighbors; the selected decision is
recorded in `figure_manifest.json` so it cannot be silently cherry-picked.

If the recorded validation split lacks one or more health classes, create a
development-only, group-safe validation holdout without changing the test set:

~~~bash
python src/tools/gnn/build_graph_dataset.py results --output /data/tuning \
  --validation-minimum-per-class 50
python src/tools/gnn/train.py /data/tuning --architecture temporal_graphsage \
  --class-multipliers 1 1 1 4 1 --output /models/temporal-tuned
~~~

The multiplier order is healthy, moved, robot fault, missing, and
occluded/degraded. The chosen values and validation metric are frozen into the
exported model artifact.

Training uses validation macro recall for early stopping and reads the test
split only during final evaluation. Reports retain zero scores for supported
classes and never convert missing class support into successful evidence.
Post-training class-bias calibration also uses validation only, maximizes
macro-F1 subject to the requested accuracy floor, and records its search and
validation report inside the deployable artifact.

## ROS modes

repair_pipeline.launch.py accepts:

- health_detector:=bayesian (default): unchanged classical pipeline.
- health_detector:=shadow: Bayesian output remains authoritative and the GNN
  publishes /gnn_landmark_health plus /gnn_health_audit.
- health_detector:=gnn: GNN owns /landmark_health; the repair manager is not
  launched.

Shadow or GNN mode requires gnn_model_artifact:=/absolute/path/model.json.
The NumPy runtime rejects incompatible feature, class, or artifact schemas.

## Inference node API

`gnn_health_node.py` requires the `model_artifact` parameter. The JSON artifact
must use schema version 1 and exactly match the ordered five-class and 17-feature
contracts in `common.py`. Unsupported schemas, feature order, class order, or
calibration-bias shapes fail node construction rather than silently degrading.

Inputs are `/graph_diagnostics`, `/landmark_observations`,
`/visibility_expectations`, and `/bayesian_landmark_health`. The node publishes
`/gnn_landmark_health` (`LandmarkHealth`) and `/gnn_health_audit`
(`LearnedLandmarkHealth`). Audit messages bind `model_id`, model SHA-256,
inference time, the strongest feature effects, influential covisible neighbors,
and agreement with the Bayesian shadow decision. The node never publishes a
repair proposal. In `gnn` mode the launch file disables the repair manager;
`shadow` mode is the required mode until every held-out safety gate passes.

Training commands reject dataset packages containing any `test` payload. Build
a train/validation-only dataset for fitting, then evaluate the frozen model
against a separately mounted test dataset. Generate the comparison dashboard
with `report.py`; it explicitly marks absent class support as N/A.
