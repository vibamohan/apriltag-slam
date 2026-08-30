# Reproducible localization experiments

This directory is the independent evaluation harness for the ROS 2 Lyrical
AprilTag localization, landmark-health, and new-landmark-epoch repair system.
The localization implementation remains the system under test; orchestration
uses its existing launch files, topics, service, and message definitions.

## Architecture and causal separation

```text
scenario YAML + frozen SDF + seed
  -> Gazebo physical state and event injection
  -> camera / IMU / wheel observations
  -> existing perception and localization nodes
  -> existing health model and repair transaction
  -> MCAP bag
  -> independent extraction, metrics, plots, and aggregation
```

Ground truth comes only from `/ground_truth/odom`,
`/simulator_ground_truth`, and the frozen SDF copied into each run. The system
under test consumes `/raw_odom`, `/landmark_observations`, graph state, and its
own health/repair messages. It does not subscribe to either ground-truth topic.
The evaluator never derives truth from an estimate or diagnosis.

## Commands

Build before running experiments:

```bash
./scripts/workspace.bash build
./scripts/run_experiments.sh --suite smoke
./scripts/run_experiments.sh --suite mentor_demo
./scripts/run_experiments.sh --suite standard
./scripts/run_experiments.sh --suite full
```

Run one YAML scenario or override its seed:

```bash
./scripts/run_experiments.sh \
  --scenario experiments/config/example_scenario.yaml --seed 1234
```

Resume the uncompleted portion of a suite and independently regenerate metrics
and plots:

```bash
./scripts/run_experiments.sh --resume results/20260809_120000_standard
./scripts/evaluate_experiment.sh results/20260809_120000_standard
./scripts/evaluate_experiment.sh results/20260809_120000_standard/runs/<run_id>
```

Execution is deliberately sequential. A failed run retains its partial bag and
logs, receives `FAILED.json`, appears in the aggregate failure count, and does
not prevent later runs from executing. `COMPLETED` is the resume marker.

## Suites and split discipline

- `smoke`: five runs—healthy, moved, occluded, noisy, and robot-pose fault.
- `mentor_demo`: eleven distinct-seed, 40-second preliminary case studies—nine
  existing repair/stress scenarios plus static and corridor healthy controls.
  This suite produces a dashboard and manuscript starter but is not a
  statistical validation study.
- `trajectory_diversity`: three long healthy open-room qualifications covering
  a continuous curved course, a figure-eight, and a square loop with sharp
  90-degree turns. Each revisits earlier poses to provide landmark-induced loop
  closure opportunities without changing the frozen eleven-case regression.
- `standard`: 64 runs over four worlds, eight conditions, and two seeds.
- `full`: 260 runs over four worlds, thirteen conditions, and five seeds.

The static and corridor worlds are development data, cluttered office is
validation, and open room is frozen final evaluation. Thresholds in the YAML
configuration are fixed across conditions; do not tune them on final runs.

The worlds provide regular/simple, corridor, cluttered, and asymmetric/open
geometries. Generation means deterministic selection and parameterization of a
versioned SDF: every run copies the exact SDF and records its SHA-256 in the
underlying trial metadata. This is preferable to regenerating an unversioned
world at evaluation time.

Diagnosis and repair both use the versioned world-specific coverage trajectory.
This prevents a generic path from turning an affected landmark outside the
camera frustum and confusing unsupported event coverage with classifier output.

## Scenario schema and failure injection

Scenarios are validated against
`experiments/config/scenario.schema.yaml`. A scenario completely specifies its
world, seed, duration, camera noise, expected outcome, event, and evaluation
thresholds. Supported physical events are:

- healthy/static;
- persistent translated or rotated landmark;
- temporary occlusion;
- removal;
- camera observation noise;
- robot odometry bias.

Gazebo's user-command service physically moves/removes entities. Occlusion is a
physical panel. Robot faults are injected into wheel odometry before the EKF.
The simulator currently exposes one truth event per run. Simultaneous
multi-landmark corruption and false-ID injection are therefore intentionally
not claimed: implementing them validly requires extending the simulator truth
message and perception injection boundary. They must not be emulated only in
the evaluator.

## Recorded sources

Each MCAP records the actual repository topics:

- observations: `/camera/image_raw`, `/camera/camera_info`, `/imu/data`,
  `/raw_odom`, `/tag_detections`, `/landmark_observations`;
- estimates: `/odom`, `/graph_diagnostics`, `/visibility_expectations`;
- diagnosis/repair: `/landmark_health`, `/repair_proposals`, `/repair_status`;
- independent truth: `/ground_truth/odom`, `/simulator_ground_truth`;
- frame audit: `/tf`, `/tf_static`.

Missing required topics or a bag shorter than 90% of the requested duration
fails the run. Missing estimates remain empty/`null`; they are never replaced
with zero.

## Alignment and metric definitions

Estimate timestamps use message stamps. Ground truth is selected by nearest
simulator timestamp only when it lies within the configured tolerance (default
0.10 s); otherwise that estimate is marked unaligned/missing. Before publishing
`/study_start`, the runner requires five timestamp-matched `/raw_odom` and
`/ground_truth/odom` samples after recording starts. Extraction estimates the
world-to-odometry transform from at least five pre-event pairs, rejects pairs
outside the declared 5 cm/0.05 rad residual gates, and fails closed rather than
using post-event data. Selected timestamps, residual maxima, and rejection
counts are stored in `features/manifest.json`.

- Position error is Euclidean translation distance.
- Orientation error is `2 acos(|q_est dot q_true|)`, in radians.
- RMSE is the square root of the mean squared aligned error.
- ATE is the position RMSE after the explicitly recorded initial-frame
  alignment used by extraction.
- Translational RPE is the RMSE of the difference between consecutive aligned
  estimated and ground-truth translations. Rotational RPE is the quaternion
  angle between consecutive estimated and ground-truth relative rotations.
- Health metrics include the five-class confusion matrix and a healthy versus
  unhealthy collapse with TP/TN/FP/FN, precision, recall, specificity, F1, and
  balanced accuracy.
- Event latency is the first correct diagnosis after the truth event time.
- Moved-class average precision ranks recorded moved posterior probabilities;
  it is unavailable when a run has no moved truth support.
- Repair success requires a committed transaction, a post-repair landmark
  error below `repair_position_threshold_m`, and absolute landmark error no
  worse than immediately before repair. This last criterion is a
  qualification/evaluation gate based on independent truth; it is not available
  to the deployed runtime. Runtime commits remain gated by held-out image
  reprojection, covariance, boundary consistency, and rollback checks.
- PRE_FAILURE, FAILURE, and POST_REPAIR robot metrics use the ground-truth event
  and committed-repair timestamps. POST_REPAIR is absent—not zero—when no repair
  commits.

## Evidence ablations

The bag is evaluated with four deterministic methods without modifying live
algorithm behavior:

- perception-only: immediate recorded quality below the frozen threshold;
- temporal-only: three consecutive perception anomalies;
- graph-only: recorded innovation Mahalanobis above the frozen chi-square gate;
- combined: the existing five-state system output.

These are declared, reproducible decision rules over recorded evidence. They
are closest-valid ablations rather than newly trained models. Their limitations
must be stated when reporting them.

The formal claim audit also requires Huber, DCS, switchable constraints,
discard/remap, overwrite, global epoch optimization, and connected-pose,
temporal-window, and observation-induced local-selection variants. All are
executable methods with method-specific trial rows; missing methods are listed
by name in `claim_audit.json` and fail the H2 support gate. Comparator evidence
must never be inferred from the proposed method's rows.

## Applicability and observability

The repair claim is conditional on an observable target revisit. A run supports
the repair claim only when the affected tag has at least three geometrically
distinct post-change viewpoints and those viewpoints jointly observe at least
two healthy anchor landmarks across at least three poses. Open-room runs that
leave the affected tag's field of view before collecting this evidence are
reported as unsupported coverage, not as successful detection or repair.

Missing and occluded/degraded classifications instead require repeated
expected-visibility misses or repeated low-quality observations. Robot-fault
classification requires shared inconsistency from at least two other landmark
groups. Geometric target viewpoints alone do not support those classes.

## Output layout

Each timestamped suite contains `suite_manifest.yaml`, aggregate metrics,
plot PDFs and plot-data CSVs, a concise `summary.txt`, and:

```text
runs/<experiment_id>/
  experiment_manifest.yaml
  scenario.yaml
  world/*.sdf
  ground_truth/{robot_pose,landmarks,failures}.csv
  estimates/{robot_pose,landmarks,health,repairs}.csv
  bag/ and rosbag -> bag
  features/*.jsonl
  metrics/*.json
  plots/*.pdf
  plots/data/*.csv
  logs/
  summary.txt
```

Every manifest records the commit, dirty state, seed, software environment,
world/scenario, trajectory, noise, failure event, thresholds, and runtime.
Plot data are retained separately from figures. Aggregate scalar metrics report
the run count, mean, median, sample standard deviation, and a deterministic
run-level bootstrap 95% confidence interval. `tables/method_comparison.csv`
contains the measured ablation table used by the aggregate method plot.

The `mentor_demo` additionally writes `tables/scenario_results.csv`,
`milestone/index.html`, and `manuscript/`. Its heterogeneous one-seed cases do
not receive bootstrap confidence intervals. Every case is marked `PASS`,
`PARTIAL`, or `FAIL` independently of process exit status, and every summarized
Gazebo run is appended to `notes/gazebo-failure-log.md`.

Build an interactive error report for any executed suite with:

```bash
python3 src/tools/evaluation/visualize_executed_examples.py results/<suite>
```

The command writes `error_visualizer/index.html`, a cross-run overview PNG,
per-example timelines, and the underlying CSV data. Timelines combine robot
absolute error, landmark translation and rotation error, health posteriors,
failure-event markers, and repair commits. Rotation repairs are validated on
their event axis: angular error must improve to at most the configured
`repair_rotation_threshold_rad`, while translation must remain below the
absolute position threshold.

## Research integrity and limitations

Failed, difficult, and missing-data runs remain in the result tree and summary.
Do not remove them. Do not tune against the final split. The harness measures
behavior; successful execution is not evidence that the proposed algorithm is
accurate. Current limitations include six available tag models, planar robot
motion, one physical event per run, approximate post-hoc evidence ablations,
and no simultaneous multi-landmark or false-ID injector.

## Publication study protocol

Generate the frozen conference study with 10 primary repetitions and 5 paired
comparator repetitions:

```bash
python3 -m localization_tools datasets generate-study-manifest diagnosis \
  manifests/diagnosis.json --repetitions 10 --comparator-repetitions 5
python3 -m localization_tools datasets generate-study-manifest repair \
  manifests/repair.json --repetitions 10 --comparator-repetitions 5
```

The diagnosis manifest contains 520 primary trials and 180 Huber, DCS, and
switchable-constraint trials. The repair manifest contains 520 primary trials
and 600 paired strategy/selection trials. These counts are frozen before formal
recording and must not be reduced after inspecting outcomes.

Record diagnosis first so that only development-split observations are used to
fit the deployable covariance and five-state health model. Then pass that exact
frozen artifact into every repair trial:

```bash
python3 src/tools/evaluation/run_study.py manifests/diagnosis.json \
  results/diagnosis artifacts/diagnosis
python3 src/tools/evaluation/run_study.py manifests/repair.json \
  results/repair artifacts/repair \
  --model-config artifacts/diagnosis/calibrated_models.yaml
```

`calibrated_models.yaml` explicitly freezes the proposal observation minimum
alongside emission, transition, threshold, and covariance parameters. Archive
it with both result trees and do not refit it after inspecting validation or
test outcomes. Use `--dry-run` first to inspect every launch command without
starting Gazebo.

## Autonomous publication run

Formal recording is resumable and retries an infrastructure failure once while
preserving the original attempt. Algorithmic rejection is a valid result and is
never retried. Run from a committed, clean study worktree:

```bash
git worktree add ../localization-study <frozen-commit>
cd ../localization-study
./scripts/run_publication_study.sh /absolute/path/to/publication-study --phase all
```

The controller writes `study_state.json` atomically and can be invoked with the
same command after interruption. Completed validated trials are skipped. Use
`--phase preflight`, `pilot`, `calibration`, `detection_qualification`,
`diagnosis`, `repair_qualification`, `repair`, `manuscript`, or `archive` to run one gate
at a time. Calibration uses three reserved seeds per development world and
condition; detection qualification uses two disjoint seeds and repair
qualification uses three more. These manifests are generated independently of
the formal repetition count and contain only the deployed proposed method.
Formal diagnosis is blocked until detection qualification passes. Formal repair
is blocked until development repair qualification reaches at least `0.80`
moved-repair success, zero false commits, at least 10% held-out improvement,
post-repair landmark error below `0.10 m`, absolute non-worsening, and positive
localization recovery. Repair manifests use world-specific
40-second trajectories with events delayed until multi-view anchor evidence
has been collected. Formal phases refuse a dirty
worktree; `--allow-dirty` is reserved for nonformal pilots. The scenario event
is triggered only after 20 target observations; robot faults require 20
observations for three distinct landmarks. The post-EKF fault injector follows
that same trigger, and evaluation uses the actual applied timestamp. Runs that
never reach the prerequisite remain archived as unsupported coverage.

After formal diagnosis, `frozen_model.json` binds the deployed YAML hash to the
manifest and Git revision. Repair refuses a missing or mismatched frozen-model
record. No validation or test result may be used to refit this model.

Every Gazebo attempt is appended to `notes/gazebo-failure-log.md`. Persistent
process failures remain in `.failed_attempts/`, block submission readiness, and
are never silently replaced. Aggregate evaluation uses trial-level clustered
bootstrap intervals and records unsupported claims as failures rather than
zeroes.

### Manuscript-readiness milestone

Before touching validation or test trials, qualify the code on disjoint
development seeds:

```bash
study=/absolute/path/to/development-qualification
./scripts/run_publication_study.sh "$study" --phase qualification
```

The default is the predeclared Q1 development seed block. One remediation cycle
may use the disjoint Q2 block by selecting a fresh output root and adding
`--qualification-round 2`. The controller rejects changing rounds inside an
existing root. Both blocks are disjoint from each other and from formal seeds;
validation and test splits remain untouched.

The final command writes `qualification_report.json` and
`qualification_report.md`. Readiness requires moved recall and moved-repair
success of at least `0.80`, exact event detection of `1.0` for missing,
occluded/degraded, and robot-fault conditions, complete event coverage, no more
than one false moved alarm per simulated hour, median detection within two
revisits, zero false repairs, and every repair accuracy/recovery gate above.
The report includes exact metrics, failed gates, manifest/model hashes, artifact
paths, revision, and reproduction commands. A missing metric fails its gate; it
is never interpreted as zero.

The final phase creates an IEEE conference-mode LaTeX draft under
`<study>/manuscript/`. Build it in an environment containing `IEEEtran`,
`latexmk`, BibTeX, and `pdfinfo`:

```bash
make -C /absolute/path/to/publication-study/manuscript
make -C /absolute/path/to/publication-study/manuscript check
```

Author names, affiliations, ORCIDs, funding, and acknowledgments are deliberate
placeholders that must be supplied before submission.

The archive phase hashes every preserved file and every bag payload. Verify and
reproduce the claim audit from a clean checkout at the frozen revision:

```bash
python3 src/tools/evaluation/study_archive.py /absolute/path/to/publication-study --verify
python3 src/tools/evaluation/reproduce_study.py \
  /absolute/path/to/publication-study /absolute/path/to/reproduction
```
## Offline simulation-time qualification

The publication study is configured for software-rendered virtual machines:
Gazebo runs at a reduced real-time factor while the 640x360 camera publishes at
10 Hz in simulation time. Vision qualification uses message header timestamps
and requires zero missing camera/detector intervals. Wall-clock throughput is
stored separately in each run's `trial.json` and is not used as an algorithmic
accuracy gate. Bags are recorded once and all Bayesian, MLP, static-GNN, and
temporal-GNN comparisons must consume those identical preserved bags.

This configuration does **not** demonstrate real-time deployment. Publications
and reports must state that real-time execution was not established on the VM.
