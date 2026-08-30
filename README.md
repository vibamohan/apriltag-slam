# Graph-aware AprilTag SLAM diagnosis and repair

The complete one-command experimental harness is documented in
[`experiments/README.md`](experiments/README.md). Start with:

```bash
./scripts/run_experiments.sh --suite smoke
```

Can a robot distinguish a moved AprilTag from camera degradation, occlusion,
absence, and robot-pose error, then repair only the affected factor-graph region
without damaging the correct map?

This repository implements a simulation-only ROS 2 and GTSAM research platform
for answering that question. It maintains a calibrated probabilistic health state
for each landmark, creates a new pose epoch for a confirmed moved landmark, and
validates a localized repair transaction before committing it.

## Research scope

The current study uses one differential-drive robot, one calibrated monocular
camera, unique Tag36h11 IDs, and one moved-then-stationary tag at a time. The five
diagnosis states are `healthy`, `moved`, `robot_fault`, `missing`, and
`occluded_or_degraded`.

Hardware claims, duplicate tag IDs, continuously moving tags, simultaneous
changes, and multiple robots or cameras are out of scope for the first study.

The repair claim is additionally conditional on target observability: after a
change, the target must be revisited from at least three geometrically distinct
poses, with at least two healthy anchors jointly supporting at least three
poses. Runs that do not meet this coverage condition are reported as
unsupported, including open-room trajectories that leave the target behind.
Missing/occluded evidence uses repeated expected-visibility misses, while a
robot-fault diagnosis requires shared inconsistency across multiple landmarks.

Every manifest duration is measured from the isolated ROS `/clock` stream.
Bag wall time is retained as an operational metric but is never substituted
for simulated exposure time; a backward clock or failure to reach the requested
simulation interval invalidates the trial.

The frozen hypotheses are:

- H1: fused perception, temporal, and graph evidence diagnoses moved landmarks
  better than perception-only and residual-only baselines.
- H2: a new landmark pose epoch preserves correct map history while a connected
  local solve updates only the affected robot poses.
- H3: held-out reprojection validation prevents harmful graph mutations while
  preserving unaffected trajectory estimates.

## Implemented pipeline

The runtime path is:

```text
Gazebo sensors -> AprilTag detector -> observation manager -> GTSAM backend
    -> graph diagnostics -> five-state health estimator -> repair proposal
    -> localized repair manager -> validated atomic graph commit
```

The implementation includes:

- deterministic Gazebo scenarios for static, noisy, degraded, occluded, removed,
  robot-fault, translated, and rotated conditions;
- four geometric layouts: warehouse, corridor, cluttered office, and open room;
- calibrated observation covariance inputs and exact observation/factor/pose joins;
- least-squares, Huber, DCS, and switchable-constraint observation models;
- five-state temporal health inference with posterior and entropy output;
- immutable landmark pose epochs, shadow mode, stale-proposal rejection, healthy
  anchor gates, camera-vs-landmark hypotheses, held-out validation, rollback
  checks, and full-graph oracle metrics;
- versioned manifests, schemas, immutable bags, deterministic replay hashes,
  bootstrap metrics, and generated claim audits.

Automated repair is experimental and defaults to disabled.

## Setup and development

The supported environment is Ubuntu 26.04 with ROS 2 Lyrical, Gazebo, and GTSAM.
The included dev container is the easiest reproducible setup.

```bash
./scripts/setup_ubuntu.bash
./scripts/workspace.bash build
./scripts/workspace.bash test
./scripts/workspace.bash sim
```

`sim-headless` launches the warehouse world without RViz. Live ROS and Gazebo
tests require permission to create DDS sockets and write Gazebo logs; restricted
sandboxes can still run the unit, schema, dry-run, and GTSAM tests.

## Reproducible studies

First run the compact A-H smoke matrix in shadow mode:

```bash
python3 -m localization_tools datasets run-trials \
  src/tools/datasets/scenarios/baseline_matrix.json results/baseline
```

Generate the balanced diagnosis study with 10 repetitions per condition, then run
the complete record/extract/replay/calibrate/evaluate workflow:

```bash
python3 -m localization_tools datasets generate-study-manifest \
  diagnosis manifests/diagnosis.json --repetitions 10 --comparator-repetitions 5
python3 -m localization_tools evaluation run-study \
  manifests/diagnosis.json results/diagnosis artifacts/diagnosis
```

After H1 passes and the calibrated model is frozen, generate the mutation-enabled
repair study:

```bash
python3 -m localization_tools datasets generate-study-manifest \
  repair manifests/repair.json --repetitions 10 --comparator-repetitions 5
python3 -m localization_tools evaluation run-study \
  manifests/repair.json results/repair artifacts/repair \
  --model-config artifacts/diagnosis/calibrated_models.yaml
```

Use `--dry-run` to validate and print trial commands without starting Gazebo, or
`--skip-recording` to regenerate derived artifacts from existing immutable bags.

Before beginning manuscript experiments, run the development-only qualification:

```bash
./scripts/run_publication_study.sh /absolute/path/to/qualification --phase qualification
```

This is qualification round Q1. If a development-only correction is required,
reserve a fresh output root and run the predeclared disjoint Q2 seeds with
`--qualification-round 2`. Never reuse a qualification root across rounds.

They leave validation and test splits untouched and produce a hashed
`qualification_report.json`. See [`experiments/README.md`](experiments/README.md)
for the exact manuscript-readiness gates and artifact layout.

## Acceptance gates

- Reproducibility: clean build and tests pass, one full trial completes, and two
  replays of the same bag have identical feature and metric hashes.
- H1: moved-vs-rest average precision beats perception-only and residual-only with
  a paired bootstrap 95% confidence interval excluding zero; no more than one false
  moved alarm per simulated hour; median detection within two revisits.
- H2: at least 10% lower held-out post-change error without exceeding the static
  95th-percentile unaffected-state drift.
- H3: within 5% of the global-oracle error on identical non-held-out factors
  incident to the repaired landmark epoch, while touching at most 25% of
  full-graph factors and using at most 50% of full-oracle runtime.
- Safety: no repair commits for healthy, robot-fault, missing, occluded, or degraded
  held-out trials.

Passing software tests does not establish these hypotheses. Only frozen held-out
study artifacts and the generated claim audit count as research evidence.

## Performance dashboard

Generate a self-contained HTML report and publication-quality PNG from any set
of evaluator outputs. Missing measurements remain visibly `N/A`.

```bash
python3 -m localization_tools evaluation visualize-metrics \
  artifacts/study/test_diagnosis_metrics.json \
  artifacts/study/test_repair_metrics.json \
  artifacts/study/test_trajectory_metrics.json \
  --output-dir artifacts/study/dashboard
```

Open `artifacts/study/dashboard/index.html`. The dashboard shows preregistered
gates, diagnosis confusion, calibration reliability, and ablation comparisons.

## Publication report export

Regenerate the comprehensive HTML report, publication figures, scenario plots,
and machine-readable tables, then package them outside the tracked source tree:

```bash
./scripts/export_publication_bundle.sh
```

The archive is written under the ignored `exports/` directory. To regenerate on
the VM and download the archive over SSH, run the host-side helper with the same
SSH target used to connect to the VM:

```bash
./scripts/download_publication_bundle.sh USER@VM_HOST /path/to/local/destination
```
