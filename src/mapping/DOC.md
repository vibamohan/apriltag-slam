# Mapping subsystem: architecture, algorithms, and code reference

This document describes the implementation under `src/mapping` as it exists in this checkout. It is both an architectural guide and a file/function index. Generated Python bytecode under `src/__pycache__` is not source and is intentionally excluded.

## 1. What the subsystem does

The package maintains a factor-graph map of a planar robot and 6-DoF fiducial landmarks, diagnoses whether inconsistent observations are caused by a moved landmark, a robot/camera fault, disappearance, or degraded visibility, and can validate and atomically commit a localized map repair. Detection and mutation are deliberately separate: the health estimator proposes; the repair planner tests an isolated snapshot; the transaction applies strict gates; only the SLAM backend can commit a versioned candidate.

```mermaid
flowchart LR
  O[Odometry] --> S[slam_backend]
  T[Tag observations] --> S
  S --> G[(GTSAM graph)]
  S --> D[Graph diagnostics]
  S --> V[Visibility expectations]
  T --> H[landmark_health_estimator]
  D --> H
  V --> H
  H --> L[Landmark health]
  H --> P[Repair proposal]
  P --> R[localized_repair_manager]
  R --> Q[repair_map service]
  Q --> C[Repair coordinator / planner / transaction]
  C -->|validated, mutation enabled| G
  C --> X[Repair status]
  X --> H
  D --> N[gnn_health_node shadow model]
```

The key safety invariant is: a high residual is evidence, not permission to edit the map. A mutation needs causal movement evidence, enough independent fit and held-out viewpoints, a landmark-motion hypothesis that beats the camera-error hypothesis, held-out reprojection improvement, valid covariance, bounded boundary damage and unaffected-state drift, adequate anchors, an unchanged base map version, and enabled mutation mode.

## 2. Coordinates and graph data model

- Robot variables are `gtsam::Pose2` in the map frame and use keys `x(index)`.
- Epoch-zero landmarks are `gtsam::Pose3` values keyed `l(id)`.
- Later landmark epochs use `e((epoch << 32) | id)`; IDs must fit 32 bits and epochs 31 bits. Epoch zero aliases `l(id)`.
- Switch variables use scalar `s(...)` values and are converted to weights with the logistic sigmoid.
- `base_camera` is the fixed transform from robot base to camera. A predicted camera-to-tag pose is `(map_base * base_camera).between(map_tag)`.
- GTSAM's `Pose3::Logmap` rotation-first tangent is reordered to `[tx, ty, tz, rx, ry, rz]` to match configured observation sigmas and the message contract.
- Every observation record preserves its ID, timestamp, robot pose index, tag ID/epoch, measurement, calibration, corners, quality information, and factor index. This is what makes reassignment and independent reprojection validation reproducible.

`GraphSnapshot` is a value copy of graph, values, observations, map version, and optimization state. All repair experimentation occurs on snapshots. `commit_candidate` accepts only a candidate based on the current map version, then increments the live version; this is an optimistic-concurrency guard against stale proposals.

## 3. Runtime flow

### 3.1 Graph construction and online SLAM

`slam_backend` receives odometry first. `GraphUpdateCoordinator::add_odometry` adds a prior for the first pose, then relative odometry factors and initial estimates for subsequent poses. An observation initializes a previously unknown landmark from the current map/base pose, fixed base/camera transform, and measured camera/tag pose. The observation is attached to the landmark's active epoch.

The backend minimizes a nonlinear least-squares objective

\[
J(\Theta)=\sum_i \rho_i\!\left(\|\Sigma_i^{-1/2}r_i(\Theta)\|^2\right),
\]

with Levenberg-Marquardt. `least_squares` uses the quadratic objective; `huber` limits outlier influence; `dcs` uses dynamic covariance scaling; and `switchable_constraints` adds an optimized sigmoid switch with its own prior. Construction rejects missing keys, duplicate variables, nonpositive noise, and unknown robust models.

Before optimization, the node computes innovation against a guarded reference landmark pose. During warm-up that reference is a running SE(3) mean and is updated only by low-residual observations, preventing the optimizer from simply absorbing a moved tag and erasing the signal. Optimization runs every configured number of observations. The node publishes map odometry, predicted visibility, and grouped diagnostics only for factors not previously published.

Visibility is a geometric expectation, not a detection: the tag must be in front of the camera (`z > 0.2 m`), have predicted area above 400 pixels, incidence below 1.35 rad, and normalized image position inside approximately `|x/z| < .58`, `|y/z| < .43`.

### 3.2 Observation factors

`TagObservationFactor` forms the transform error between measured and predicted camera/tag poses, applies `Pose3::Logmap`, and returns translation then rotation. Jacobians are numerical derivatives of the exact residual, avoiding a convention mismatch.

`TagCornerFactor` projects four tag-plane corners. For a camera-frame point `(X,Y,Z)`, it computes normalized coordinates, radial distortion `1+k1 r²+k2 r⁴+k3 r⁶`, tangential distortion from `p1,p2`, then intrinsics `(fx, fy, cx, cy)`. The residual is eight observed-minus-predicted pixel coordinates. A corner at or behind the camera fails closed with a large residual. This factor is used for repair hypothesis scoring and held-out validation because corner pixels retain information hidden by a precomputed pose estimate.

`SwitchableTagObservationFactor` returns `sigmoid(s) * r`. A scalar prior favors an enabled constraint, while a contradictory measurement can push its weight down.

### 3.3 Diagnostics and causal health inference

`DiagnosticCoordinator::prepare` groups new target factors and derives innovation magnitude, independent viewpoints, neighbor inconsistency, candidate reference displacement/rotation, and candidate dispersion. Anchor-only leave-one-landmark-out poses prevent the suspect target from defining its own diagnosis. Publication cursors make batches incremental.

`classify_evidence` distinguishes:

- target-local movement: sufficient innovation and viewpoints, a material translation or rotation, plausible candidate coherence, and neighbor inconsistency below the local threshold;
- robot fault: high residual shared across at least the configured number/fraction of distinct neighboring landmarks;
- noncausal or ambiguous inconsistency: insufficient geometry or an incoherent candidate that does not clear the stronger residual gate.

`candidate_movement_score` is the larger of normalized translation and normalized rotation. Peer dominance prevents a healthy tag dragged through shared robot variables from winning over the truly moving tag. `candidate_translation_spread` measures the maximum long-window deviation from the candidate centroid. A stable-candidate fallback can recover persistent small but geometrically repeatable changes. A confirmed `MOVED` result is latched until a committed new epoch, so later graph adaptation cannot relabel stale geometry as healthy.

The Bayesian health model has five states: `HEALTHY`, `MOVED`, `ROBOT_FAULT`, `MISSING`, and `OCCLUDED_OR_DEGRADED`. Its prediction is

\[
p^-_j=\sum_i p_i T_{ij},
\]

and its observation update adds independent Gaussian feature log-likelihoods before log-sum-exp normalization. The features are residual, observation quality, neighbor inconsistency, candidate dispersion, and visibility. Missing detections follow a separate likelihood using predicted detection probability: repeated high-probability misses favor `MISSING`; low-probability misses favor occlusion/degradation. Entropy reports uncertainty. Updates are rate-limited in simulation time, and histories reset across run IDs and map versions.

`HealthStateMachine` centralizes first-observation behavior, normal and post-repair miss grace, miss cadence/count, proposal suppression, rejection retry, and committed-repair reset. A proposal additionally needs temporal confirmation/probability, a material change, enough post-boundary observations, at least two healthy anchors, and at least three supported viewpoints.

### 3.4 Repair planning, validation, and commit

`localized_repair_manager` converts a ROS proposal to `RepairPlanRequest`, calls the SLAM service, and republishes the returned status. `RepairCoordinator::execute` runs the planner and transaction and packages both the decision and scientific metrics.

Observation selection sorts deterministically by timestamp/ID, chooses chronologically separated, geometrically independent held-out viewpoints, and removes them from the fit request. With too few independent viewpoints, held-out validation remains unsupported and therefore fails closed; it is never reported as zero error.

`RepairScoring::hypothesis` compares two explanations on identical training corners:

1. landmark hypothesis: optimize the proposed landmark pose while tightly conditioning robot poses;
2. camera/robot hypothesis: introduce a shared camera correction instead.

It tries deterministic planar yaw starts to avoid mirrored planar-tag basins and retains the best finite start or LM endpoint. `robust_pose_mean` iteratively averages SE(3) tangent residuals with robust weighting. The independently reconstructed proposal remains authoritative rather than allowing coupled pose/tag optimization to absorb the move.

Candidate strategies are:

- `new_landmark_epoch`: preserve history, create a new key, and reassign only selected observations;
- `global_epoch_optimization`: epoch semantics with global optimization;
- `overwrite`: replace the original landmark value while retaining factor history;
- `discard_remap`: remove historical factors for the target and attach selected observations to the replacement.

Region policies are `observation_induced`, `temporal_window`, `connected_poses`, and `global_graph`. Connected regions expand symmetrically only within the configured factor budget. Local optimization extracts factors touching adjustable keys and adds priors at the adjustable/fixed boundary. Held-out factors are excluded from both local fitting and the global oracle. Local and global values are compared on the same repaired-epoch training factors.

Held-out scoring reports pixel RMSE and objective before/after. The plan also computes marginal covariance, boundary-factor error increase, and RMS drift of every supposedly unaffected pose/landmark. `RepairTransaction` rejects any failed gate with an explicit reason. Shadow mode always rejects mutation after producing metrics. In mutation mode an accepted candidate is committed atomically only if its base map version still matches.

## 4. Configuration

`config/health.yaml` configures the estimator. Important groups are residual/viewpoint/material-motion thresholds; neighbor fractions and peer-dominance memories; confirmation and moved-latch counts; stable-candidate window/spread; repair boundary/minimum observations/anchors; miss grace, persistence, and update cadence; and the 5×5 transition plus 5×5 emission mean/deviation arrays. The checked-in override uses `confirmation_count: 4`; constructor defaults are fallback values, not necessarily runtime values. Invalid ordering or unsafe ranges throw at startup.

`config/repair.yaml` configures the manager/planner/transaction. Mutation is off by default. It selects strategy and region policy, corner and robot-conditioning sigmas, movement-hypothesis and held-out improvement ratios, maximum held-out pixel error, viewpoint separation, local factor budget, boundary priors, covariance/boundary/drift/error gates, and minimum anchor/observation/viewpoint counts. Treat this file as the experimental policy record; report it with result artifacts.

### 4.1 Checked-in effective parameter values

The following values are the explicit YAML overrides in this checkout. Parameters not listed in YAML retain their constructor defaults. The distinction matters when reproducing a run: ROS parameter files provide overrides; they do not replace the declaration code.

| Health estimator parameter | YAML value | Meaning |
|---|---:|---|
| `residual_threshold` | 3.0 | normalized innovation at which ordinary residual evidence becomes high |
| `confirmation_count` | 4 | causal updates required before proposal eligibility |
| `decision_probability` | 0.90 | minimum moved posterior used by the confirmation logic |
| `evidence_update_period` | 0.10 s | simulation-time rate limit, removing host/render-rate dependence |
| `minimum_repair_observations` | 6 | minimum post-boundary records before proposal; three can fit and three can validate |
| `minimum_moved_viewpoints` | 3 | distinct graph-pose support for movement |
| `maximum_single_neighbor_candidate_dispersion` | 0.030 | coherence allowance in the ambiguous one-neighbor case |
| `minimum_moved_candidate_dispersion` | 0.002 | floor used in candidate-geometry discrimination |
| `minimum_moved_translation` / `minimum_moved_rotation` | 0.035 m / 0.150 rad | material-motion qualification for diagnosis |
| `minimum_repair_translation` / `minimum_repair_rotation` | 0.09 m / 0.15 rad | stricter mutation-proposal effect floor; either mode may qualify |
| `candidate_dominance_ratio` / `candidate_rotation_dominance_ratio` | 1.15 / 1.50 | target-versus-peer causal dominance |
| `candidate_peer_memory_seconds` | 3.0 s | peer comparison horizon |
| `moved_latch_confirmation_count` | 4 | evidence count that latches movement through graph adaptation |
| `maximum_unconfirmed_repair_neighbor_inconsistency` | 0.10 | local-neighbor ceiling for proposal without an existing latch |
| stable candidate window / confirmations / max spread | 15 / 10 / 0.005 m | persistent coherent-candidate fallback |
| stable candidate minimum translation / rotation | 0.010 m / 0.020 rad | fallback materiality floors |
| `maximum_target_local_neighbor_inconsistency` | 0.725 | upper fraction for target-local attribution |
| `single_neighbor_residual_threshold` | 5.0 | stronger innovation required with one inconsistent neighbor |
| `incoherent_candidate_residual_threshold` | 22.0 | exceptional evidence needed to accept an incoherent zero-neighbor candidate |
| robot-fault neighbor fraction / count / consensus window | 0.75 / 2 / 0.2 s | distributed shared-fault evidence |
| miss confirmation / persistent count | 6 / 12 | temporary degradation then permanent absence thresholds |
| `post_repair_miss_grace_seconds` | 10.0 s | protected initialization interval for a committed epoch |
| `repair_boundary_moved_probability` | 0.10 | moved-belief requirement for including the last healthy-labeled high-residual sample |

Constructor-only health defaults include ordinary `miss_grace_seconds = 2.0`, `miss_update_period = 1.0`, and the 25 transition, emission-mean, and emission-standard-deviation values. Their layout is row-major: five consecutive entries per source state for the transition matrix, and five features per health state for emissions. Constructor validation requires, among other relationships, robot-fault fraction above the target-local ceiling, incoherent residual above single-neighbor residual above ordinary residual, persistence count above miss confirmation, repair boundary probability below decision probability, and moved-latch count no lower than proposal confirmation.

| Repair/backend parameter | YAML value | Meaning |
|---|---:|---|
| manager and backend `mutation_enabled` | `false` / `false` | two-layer fail-closed mutation control |
| `base_camera_xyz_rpy` | `[0.20, 0, 0.68, -1.5708, 0, -1.5708]` | fixed base-to-optical-camera transform |
| observation robust model / scale | `least_squares` / 1.0 | online observation loss selection |
| health candidate residual / translation / rotation | 3.0 / 0.035 m / 0.045 rad | backend diagnostic candidate filters |
| health reference update gain / warm-up | 0.1 / 6 | guarded reference averaging |
| health diagnostic viewpoint translation / rotation | 0 / 0 | pose-graph nodes themselves establish diagnostic independence |
| repair corner sigma | 1.5 px | whitening for corner reprojection factors |
| movement hypothesis ratio | 0.90 | landmark score must be below 90% of camera score |
| held-out improvement ratio / max RMSE | 0.50 / 10 px | at least 50% reduction and absolute usable-error ceiling |
| boundary prior / robot conditioning sigma | `1e-6` / 0.02 | fixed-boundary and hypothesis conditioning strengths |
| repair viewpoint translation / rotation | 0.03 m / 0.02 rad | held-out spatial independence |
| maximum local factor fraction | 0.35 | region expansion budget relative to candidate graph |
| minimum held-out viewpoints | 3 | independent validation support |

The final transaction has additional hard-coded operating limits: at least two healthy anchors, at least three anchor-supported viewpoints, translation no greater than 2 m, and rotation no greater than 1.57 rad. These are checked in `repair_transaction.cpp`, not supplied by YAML.

### 4.2 Declared defaults not overridden by the checked-in YAML

These values still affect runtime unless a launch file or command-line parameter overrides them.

| Node | Parameter and declaration default | Algorithmic effect |
|---|---|---|
| backend | `run_id = "unset"` | Provenance label copied into visibility and diagnostics; production runs should supply a unique value. |
| backend | `optimize_every_observations = 5` | Accepted observations are accumulated; optimization and diagnostic publication run on every fifth accepted observation globally. |
| backend | `repair_strategy = "new_landmark_epoch"` | Selects history-preserving epoch candidate unless externally overridden. |
| backend | `repair_region_policy = "connected_poses"` | Expands repair adjustability through connected pose variables under the factor budget. |
| estimator | `miss_grace_seconds = 2.0` | Suppresses expected-miss counting shortly after a real detection. |
| estimator | `miss_update_period = 1.0` | Minimum simulation-time spacing between counted misses. |
| manager | `repair_region_policy = "connected_poses"` | Used only as metadata in manager-local rejection messages; backend planner policy is authoritative for executed repair. |
| manager | `repair_strategy = "new_landmark_epoch"` | Used only as manager-local rejection metadata. |
| GNN | `model_artifact = ""` | Empty is invalid and raises at startup; a JSON artifact path is mandatory. |

The estimator also declares `transition_matrix`, `emission_feature_means`, and `emission_feature_stddevs` from the 25-element constructor arrays described above. The checked-in health YAML does not replace them. Launch files outside this directory may override any declared parameter, so a reproducible run must preserve the effective ROS parameter dump in addition to these YAML files.

## 5. ROS interfaces and ownership

| Component | Consumes | Produces/serves | Owns |
|---|---|---|---|
| `slam_backend` | odometry, landmark observations, repair service requests | graph diagnostics, visibility expectations, map odometry, repair replies | live graph, active epochs, reference poses, map version |
| `landmark_health_estimator` | observations, diagnostics, visibility, repair status | landmark health, repair proposals | beliefs, causal histories, miss/proposal lifecycle |
| `localized_repair_manager` | repair proposals, landmark health | `commit_landmark_repair` requests, repair status | latest health-label cache and request routing |
| `gnn_health_node.py` | graph diagnostics, observations, visibility, optional classical health | learned landmark health and audit | learned-model caches/history only |

## 6. File and function reference

### Build and configuration

- `CMakeLists.txt` defines the C++17 package, health and GTSAM libraries, three ROS executables, Python installation, configuration installation, and both GTest targets.
- `package.xml` declares ROS 2, message, geometry/navigation, Eigen, GTSAM, Python, and test dependencies plus the `ament_cmake` build type.
- `config/health.yaml` is the complete runtime policy for Bayesian/causal health inference.
- `config/repair.yaml` is the complete repair experiment and safety-gate policy.

### Public headers

- `diagnostic_coordinator.hpp` declares `DiagnosticBatch` and `DiagnosticCoordinator`. `prepare` returns only unpublished factor groups plus anchor-conditioned candidate poses; `published_size` reads a cursor; `mark_published` advances it.
- `graph_update_coordinator.hpp` declares the odometry sequence helper. `add_odometry` adds the first prior or next relative edge; `map_base_pose` lifts its current `Pose2`; inline `initialized`, `pose_index`, and `pose` expose state.
- `gtsam_backend.hpp` defines `OptimizationSummary`, `FactorDiagnostic`, `ObservationFactorRecord`, `GraphSnapshot`, and `GtsamBackend`. Static `pose_key`, `landmark_key`, and `landmark_epoch_key` encode graph identity. Add methods validate and append priors/odometry/landmarks/observations. `create_epoch_candidate`, `create_overwrite_candidate`, and `create_discard_remap_candidate` implement their named history semantics. `optimize` and `optimize_localized` solve full/local graphs. `factor_diagnostics`, `marginal_covariance`, `snapshot`, `restore`, `commit_candidate`, `contains`, `estimate`, `graph`, inline `map_version`, and inline `observation_records` expose controlled backend state.
- `health_evidence.hpp` defines causal input/threshold/result records. `classify_evidence`, `candidate_movement_score`, `candidate_dominates_peer_motion`, `candidate_translation_spread`, `observation_quality`, and `visibility_detection_probability` are pure deterministic feature functions.
- `health_state_machine.hpp` defines `MissPolicy`, per-landmark temporal/proposal state, and lifecycle methods: `state`, `find`, `observe`, `register_expected_miss`, `clear_misses`, `allow_new_proposal`, and `commit_repair`.
- `landmark_health_model.hpp` declares state enum, constexpr `index` and `wire_value` conversions, evidence, probability/belief, model parameters, and the Bayesian model. `LandmarkHealthModel` validates/constructs the model; `predict`, `update_log_likelihood`, `update`, `update_missed_detection`, `most_likely`, and `entropy` implement inference.
- `pose_conversions.hpp` contains inline `to_pose3`, `to_pose2`, and `to_message`; quaternion conversion is normalized through GTSAM and planar conversion extracts yaw.
- `repair_coordinator.hpp` declares the aggregate repair result and `execute`, the façade joining planner and transaction.
- `repair_observation_selection.hpp` declares the held-out/fit partition and deterministic `select_repair_observations`.
- `repair_planner.hpp` declares request/options/plan structures and `RepairPlanner::create`, including all hypothesis, oracle, held-out, covariance, locality, and timing outputs.
- `repair_scoring.hpp` declares `HeldOutError` and scoring functions `robust_pose_mean`, `hypothesis`, `held_out`, and `boundary_error_increase`.
- `repair_transaction.hpp` declares transaction limits, result status/reason, and `commit_repair`.
- `tag_observation_factor.hpp`, `tag_corner_factor.hpp`, and `switchable_tag_observation_factor.hpp` declare the three custom GTSAM factors, their constructors and `evaluateError`; the first two also expose explicit residual logic and the observation factors expose measurement/extrinsic accessors.

### Core implementations

- `src/slam/gtsam_backend.cpp`: `diagonal_noise` creates checked diagonal models and `require_positive` rejects unsafe noise. `pose_key`, `landmark_key`, and `landmark_epoch_key` encode variables. `add_pose_prior`, `add_odometry`, `add_landmark_prior`, `add_landmark_initial`, and `add_tag_observation` construct validated graph state and choose robust factors. `create_epoch_candidate`, `create_overwrite_candidate`, and `create_discard_remap_candidate` copy and surgically transform snapshots. `optimize` runs LM and records error/runtime/factor counts. `optimize_localized` extracts the involved subgraph, freezes its boundary with priors, solves, and merges adjustable values only. `factor_diagnostics` evaluates observation factors; `marginal_covariance` requires an optimized graph; `snapshot`/`restore` copy state; `commit_candidate` enforces map version; `contains`, `estimate`, `graph`, `map_version`, and `observation_records` expose state without mutation.
- `src/slam/tag_observation_factor.cpp`: `lift_planar_pose`, `translation_rotation_order`, constructor, `residual`, and `evaluateError` implement the transform residual and numerical Jacobians.
- `src/slam/tag_corner_factor.cpp`: constructor validates calibration/tag size/noise; `residual` implements four-corner projection and distortion; `evaluateError` supplies numerical Jacobians for robot, landmark, and camera correction.
- `src/slam/switchable_tag_observation_factor.cpp`: constructor stores geometry; `evaluateError` scales the base residual with a sigmoid and applies product-rule Jacobians.
- `src/slam/graph_update_coordinator.cpp`: `add_odometry` owns pose indexing and relative measurement creation; `map_base_pose` lifts the current pose.
- `src/slam/diagnostic_coordinator.cpp`: `prepare` groups incremental factor diagnostics and candidate poses; `published_size` and `mark_published` maintain publication progress.
- `src/slam_backend.cpp`: `SlamBackendNode` declares/validates parameters and wires ROS I/O. `on_odom` advances the graph. `publish_visibility` performs geometric field-of-view prediction. `on_obs` initializes landmarks, estimates noise, updates guarded references, records prefit innovation, optimizes, and publishes. `on_repair` invokes the safe repair pipeline and updates the active epoch/reference only on commit. `publish_map_odometry` emits the latest estimate. `publish` constructs grouped diagnostics, leave-one-target-out anchor candidates, viewpoint/neighbor statistics, marginals, and messages. `main` initializes, spins, and shuts down ROS.
- `src/health_evidence.cpp`: `classify_evidence` maps residual, viewpoints, displacement, dispersion, and neighbor evidence into supported local/shared booleans. `candidate_movement_score` returns the larger normalized translation/rotation; `candidate_dominates_peer_motion` applies the configured ratio when peer evidence is positive; `candidate_translation_spread` returns maximum 3-D deviation about the centroid. `observation_quality` combines detector margin and area; `visibility_detection_probability` multiplies saturated area by nonnegative incidence cosine.
- `src/landmark_health_model.cpp`: constructor validates 25-element stochastic/finite parameter arrays and initializes emissions. `predict` applies transitions. `update_log_likelihood` normalizes safely. `update` applies Gaussian emissions. `update_missed_detection` applies visibility-conditioned absence likelihood and persistent-missing behavior. `most_likely` is argmax; `entropy` computes `-Σp log p`.
- `src/health_state_machine.cpp`: constructor validates timing policy. `state` creates/accesses state; `find` is noncreating lookup; `observe` records detection; `register_expected_miss` applies grace, cadence, and duplication rules; `clear_misses` returns and resets the streak; `allow_new_proposal` clears suppression after a validation rejection; `commit_repair` resets health/proposal state and starts post-repair grace.
- `src/landmark_health_estimator.cpp`: `LandmarkHealthEstimator` declares and relationally validates every threshold, builds the state machine/model, and connects topics. `quality`, `detection_probability`, and `stamp_seconds` are conversion helpers. `consider_miss` de-duplicates expected misses. `update` performs rate limiting, evidence extraction, causal/peer/stability reasoning, Bayesian update, moved latching, health publication, and proposal gating. `update_miss` handles absence belief and temporary-versus-persistent missing classification. `publish_health` serializes diagnostic health, `fill_belief` writes label/posterior/entropy/count, and `publish_proposal` freezes the change boundary, gathers post-change observations and healthy anchors, checks support, then publishes. `main` runs the node.
- `src/repair/repair_observation_selection.cpp`: `select_repair_observations` orders records reproducibly, finds independent held-out viewpoints using translation/rotation separation, and returns the complementary fit request.
- `src/repair/repair_planner.cpp`: `anchor_conditioned_robot_pose` reconstructs robot poses from healthy anchors. `robust_pose_mean` robustly averages SE(3). `RepairScoring::hypothesis` fits landmark-vs-camera explanations with deterministic yaw starts; `held_out` evaluates untouched corner observations and fails closed when absent; `boundary_error_increase` evaluates cross-boundary factors. Internal `create_candidate` dispatches strategy and `validate_repair_planner_options` rejects invalid policy combinations. The constructor validates once. `create` performs selection, hypothesis competition, candidate creation, bounded region selection, matched global oracle/local solve, held-out validation, covariance/locality metrics, and returns an immutable plan.
- `src/repair/repair_transaction.cpp`: `commit_repair` applies every plan/threshold gate in a fixed fail-closed order, returns the precise rejection reason, honors shadow mode, catches stale-version commit failure, and reports committed state only after backend mutation succeeds.
- `src/repair/repair_coordinator.cpp`: `execute` validates proposal shape, invokes planner/transaction, measures planning and transaction time, and copies decision plus plan metrics into one response.
- `src/localized_repair_manager.cpp`: `LocalizedRepairManager` loads options/limits and creates ROS client/subscriber/publisher. `handle` converts proposal poses and evidence IDs and dispatches the service request; `publish_rejection` emits an exact local failure when the service cannot be used. The service completion path publishes exact repair state, reason, affected IDs, and metrics. `main` runs the node.
- `src/gnn_health_node.py`: provides a non-mutating learned comparison path. `safe` replaces nonfinite inputs. `Model.__init__` loads and validates JSON metadata/weights; `linear` applies a named dense layer; `predict` executes the configured MLP or GraphSAGE message-passing network and softmax. `GnnHealthNode.__init__` loads parameters/model and wires subscriptions/publication. `observation`, `visibility`, and `classical_health` cache the three auxiliary streams. `features` assembles normalized raw and contextual inputs. `temporal` maintains fixed per-landmark history and its aggregates. `derived` calculates neighborhood/temporal graph features. `diagnostic` is the ROS callback and timestamp adapter. `infer` runs prediction, quality checks, publication, attribution, and shadow-analysis recording. Module `main` initializes, spins, destroys, and shuts down the node. It is a shadow evaluator and cannot authorize repair.

### Tests

- `test/test_landmark_health_model.cpp`: `test_parameters` builds deterministic model inputs. Tests cover normalized healthy classification, moved and robot-fault evidence, high- versus low-detection-probability misses, malformed parameters, local/shared causal separation, peer dominance, long-window stability, single/zero-neighbor edge cases, distributed robot-fault requirements, rejection of covariance-amplified millimetric changes, material rotation, escape from stale-reference basins, miss timing/post-repair grace, and proposal lifecycle.
- `test/test_gtsam_backend.cpp`: `map_base` is a test lift helper. Tests cover pose conversion; graph update and diagnostic cursors; unsupported held-out validation; robust SE(3) mean; shadow-mode rejection; exact/behind-camera corner behavior; residual convention/Jacobians; graph construction and optimization; diagnostics, marginals, and immutable snapshots; post-optimization variables; epoch/overwrite/discard-remap semantics; localized candidates, chronological independent holdout, fixed corner hypothesis, and all region policies; transaction rejection for anchors/epoch/camera/held-out failures; acceptance of an independently validated epoch; and execution of all four robust observation models.

## 7. Detailed per-file algorithm reference

This section is the implementation-level companion to the shorter index above. Each maintained file has its own subsection. For functions, “algorithm” describes the order of computation, the state read or changed, the rejection conditions, and the meaning of the return value. Constructors are included because most of them perform policy validation or establish invariants; trivial field accessors are described together when they perform no computation. Anonymous helpers are documented with the source file that owns them.

### 7.1 `CMakeLists.txt`

This is the build graph for the package. It selects C++17, finds ROS 2, Eigen, GTSAM, and interface dependencies, then creates a health library and a GTSAM/repair library so deterministic logic can be tested without spinning ROS nodes. It builds the SLAM backend, health estimator, and repair manager executables against those libraries; installs the Python shadow node, headers, executables, and YAML configuration; and registers the two GTest binaries when testing is enabled. The ordering matters: factor and repair implementations are compiled into the backend library before node executables link it, so there is one implementation of graph mutation and transaction behavior.

### 7.2 `package.xml`

This is the ROS package contract consumed by `ament`. It names build-tool, compile/runtime, and test dependencies separately, exports `ament_cmake` as the build type, and provides package metadata. It contains no runtime algorithm, but it determines whether message types, GTSAM/Eigen headers, Python runtime support, and GTest are available in clean installations rather than only in the developer workspace.

### 7.3 `config/health.yaml`

This file supplies ROS parameter overrides to `landmark_health_estimator`. Its sections tune causal classification, temporal confirmation, peer comparison, stable-candidate fallback, proposal eligibility, missing-detection timing, and the hidden-state model. Arrays are row-major: transition entries are grouped by source state and emission entries by state then feature. At startup, the node combines these overrides with declared defaults and checks cross-parameter relationships; therefore the file is an experimental policy input, not an unchecked bag of constants. The effective values and their interpretation are listed in Section 4.1.

### 7.4 `config/repair.yaml`

This file configures both the repair manager and backend. It selects shadow versus mutation operation, factor robustness, repair strategy, region policy, pixel-domain scoring, viewpoint independence, and transaction limits. The algorithmic consequence is fail-closed: unsupported holdout geometry, excessive covariance/drift/boundary damage, a losing movement hypothesis, or either disabled mutation switch prevents a graph commit. A result artifact should preserve this file because changing it changes the scientific acceptance test.

### 7.5 `include/robot_mapping/pose_conversions.hpp`

This header deliberately keeps the three coordinate conversions inline and shared by all nodes.

- `to_pose3(pose)` constructs a GTSAM quaternion in `(w,x,y,z)` order, lets `Rot3` normalize/interpret it, copies XYZ into a `Point3`, and returns the resulting rigid transform. It preserves all six pose degrees of freedom.
- `to_pose2(pose)` copies X and Y and computes yaw with the standard quaternion `atan2` identity. Z, roll, and pitch are intentionally discarded because robot graph variables are planar.
- `to_message(pose)` copies the `Pose3` translation and converts `Rot3` back to a normalized quaternion, assigning ROS fields explicitly to avoid component-order mistakes.

### 7.6 `include/robot_mapping/tag_observation_factor.hpp`

This file declares the binary factor connecting a planar robot pose to a spatial landmark pose. The constructor freezes the graph keys, measured camera-to-tag transform, calibrated base-to-camera transform, and noise model. `residual` is private so every caller uses one coordinate convention. `evaluateError` is the optimizer entry point and optionally fills both Jacobians. `measurement()` and `base_camera()` return immutable references used by diagnostics and candidate reconstruction; they do not recompute or mutate anything.

### 7.7 `src/slam/tag_observation_factor.cpp`

- `lift_planar_pose(pose)` embeds `(x,y,yaw)` in SE(3) as translation `(x,y,0)` and a Z-axis rotation. This is the only dimensional lift used by the factor.
- `translation_rotation_order(log)` converts GTSAM's rotation-first tangent vector to the project's translation-first `[tx,ty,tz,rx,ry,rz]` order, keeping configured sigmas aligned with residual components.
- `TagObservationFactor(...)` delegates key/noise ownership to the GTSAM base class and stores the two fixed transforms.
- `residual(map_base,map_tag)` lifts the robot, composes the camera pose, predicts camera-to-tag with `between`, computes the group error `measurement.between(prediction)`, applies the SE(3) logarithm, and reorders its tangent. Zero therefore means the measured and predicted transforms agree.
- `evaluateError(...)` evaluates that exact residual once, then, only when requested, uses GTSAM numerical derivatives with respect to `Pose2` and `Pose3`. Numerical differentiation is intentional: it guarantees that Jacobians follow the same lift, compose, `between`, Logmap, and component-order convention as the value calculation.

### 7.8 `include/robot_mapping/tag_corner_factor.hpp`

This header declares the three-variable pixel factor used during repair: robot pose, landmark pose, and a shared camera correction. The constructor captures calibration, distortion, observed corners, tag size, and noise. `residual` performs the calibrated projection; `evaluateError` exposes it to GTSAM and supplies Jacobians for all three variables. Keeping camera correction explicit allows the planner to compare “landmark moved” against “camera/robot calibration shifted” on identical pixels.

### 7.9 `src/slam/tag_corner_factor.cpp`

- `TagCornerFactor(...)` validates positive tag size, usable focal lengths, finite calibration/corners/distortion, and an eight-dimensional noise model before storing inputs. Invalid calibration is rejected before optimization can turn it into misleading scores.
- `residual(map_base,map_tag,correction)` lifts the robot pose, composes base-to-camera and the candidate correction, transforms each of four fixed tag-plane corners into the camera frame, and rejects nonpositive depth with a deliberately large error. For visible points it divides by depth, applies radial terms through `r^6`, adds tangential distortion, applies focal length/principal point, and returns observed minus predicted `(u,v)` for all corners. Thus the squared whitened norm is a pixel-domain fit objective.
- `evaluateError(...)` returns `residual` and computes any requested robot, landmark, and correction Jacobians by numerical differentiation of that same projection. This preserves agreement through depth checks and nonlinear lens distortion.

### 7.10 `include/robot_mapping/switchable_tag_observation_factor.hpp`

This header declares a ternary robust factor whose third variable is a scalar switch logit. The constructor stores keys, transforms, and noise. `evaluateError` scales the ordinary tag residual by a differentiable sigmoid weight. The immutable `measurement()` and `base_camera()` accessors let diagnostics recover the underlying geometry without exposing writable state.

### 7.11 `src/slam/switchable_tag_observation_factor.cpp`

- `SwitchableTagObservationFactor(...)` initializes the ternary factor and stores the measurement/extrinsic exactly as the nonswitchable factor does.
- `evaluateError(map_base,map_tag,switch_logit,...)` first obtains the base six-vector residual, maps the unbounded scalar to `w=1/(1+exp(-s))`, and returns `w*r`. Robot and landmark Jacobians are the base Jacobians multiplied by `w`; the switch Jacobian is `w(1-w)r` by the product rule. A separate prior added by the backend favors `w≈1`, while a persistently contradictory observation can pay that prior cost and reduce its influence.

### 7.12 `include/robot_mapping/graph_update_coordinator.hpp`

This small state-owner prevents odometry indexing logic from leaking into the ROS node. `add_odometry` is the only mutator. `map_base_pose` performs the planar lift. `initialized()`, `pose_index()`, and `pose()` are constant-time observations of cached state and cannot change the graph.

### 7.13 `src/slam/graph_update_coordinator.cpp`

- `add_odometry(backend,pose)` branches on the first sample. For the first sample it inserts pose key zero with a prior, sets the cache, and marks initialization. Later it computes the relative transform from the cached absolute odometry pose to the new one, increments the index, adds an odometry factor plus an initial estimate for the destination, and replaces the cache. This converts an absolute input stream into a connected relative pose chain without double-incrementing indices.
- `map_base_pose()` converts the cached `Pose2` to SE(3) using yaw and zero height/roll/pitch. Callers use it for landmark initialization before a graph estimate is available.

### 7.14 `include/robot_mapping/gtsam_backend.hpp`

This is the policy-free graph ownership contract. `OptimizationSummary`, `ObservationFactorRecord`, `GraphSnapshot`, and `FactorDiagnostic` carry, respectively, solver metrics, reproducible measurement provenance, isolated graph state, and per-factor residual evidence. Key encoders establish the identity scheme. Add methods validate and append graph data; candidate methods implement history semantics on copies; solve methods update estimates; query methods expose read-only state; and `commit_candidate` is the only candidate-to-live mutation route. Inline `map_version()` and `observation_records()` return immutable stored values in O(1) and do no inference.

### 7.15 `src/slam/gtsam_backend.cpp`

- `diagonal_noise(sigmas)` (three- and six-element overloads) verifies every sigma is finite and positive, copies it into a GTSAM vector, and creates a diagonal Gaussian model. The overloads keep Pose2 and Pose3 dimensions explicit.
- `require_positive(model)` rejects null, dimensionally invalid, non-Gaussian, or nonpositive noise before a custom factor is accepted.
- `pose_key`, `landmark_key`, and `landmark_epoch_key` encode `x`, `l`, and `e` symbols. Epoch zero aliases the original landmark; later epochs pack epoch and 32-bit ID after checking overflow, making historical identities deterministic.
- `add_pose_prior` rejects duplicate keys, constructs checked noise, appends a Pose2 prior, and inserts its initial value.
- `add_odometry` requires the source to exist and destination not to exist, adds a `BetweenFactor<Pose2>`, and inserts the destination estimate. This prevents disconnected or multiply initialized pose chains.
- `add_landmark_prior` rejects duplicate landmark identity, adds a Pose3 prior with checked six-axis noise, and inserts the pose.
- `add_landmark_initial` inserts an unconstrained initial landmark after duplicate checking; observation factors subsequently constrain it.
- `add_tag_observation` resolves the requested epoch key, checks both endpoint values and measurement metadata, builds base diagonal noise, then selects least-squares, Huber, DCS, or switchable construction. Switchable mode also inserts a unique scalar and its enabling prior. Finally it appends an `ObservationFactorRecord` whose factor index and calibration make later reassignment and pixel validation reproducible.
- `create_epoch_candidate` copies the baseline, creates a new epoch key, and rewrites only named target observation factors/records to that key. It rejects epoch zero, collisions, absent IDs, mismatched landmarks, and incomplete selections, so old observations remain attached to old physical history.
- `create_overwrite_candidate` copies the snapshot and replaces the original landmark value while leaving every historical factor association unchanged. It is intentionally a different semantic choice from creating an epoch.
- `create_discard_remap_candidate` copies the baseline, removes target history that is not selected, remaps selected observations to the replacement target, rebuilds factor indices/records consistently, and installs the proposed value. The reconstruction avoids dangling provenance after factor deletion.
- `optimize` chooses current estimates as the next start when available, measures initial graph error, runs Levenberg-Marquardt, stores the optimized values, measures final error and elapsed steady-clock time, and reports graph/value counts. Exceptions propagate rather than being converted to scientific success.
- `optimize_localized(adjustable,prior_sigma,excluded)` validates keys and sigma, selects nonexcluded factors touching the adjustable region, discovers fixed boundary keys, builds a subgraph with strong priors at their current values, solves it, and merges only adjustable results into the candidate estimate. It then reports errors for the localized objective. This lets boundary variables condition a repair without silently moving them.
- `factor_diagnostics()` evaluates every recorded observation at the best available values, whitens the residual through its factor noise model, and returns keys, vector, and squared norm with the original factor index. Non-observation factors are not mislabeled as landmark evidence.
- `marginal_covariance(key)` requires an optimized estimate and existing key, constructs GTSAM marginals over the current graph/estimate, and returns the requested covariance; singularity remains an error for the caller to gate.
- `snapshot()` allocates a monotonically increasing snapshot ID and value-copies graph, best values, observation provenance, and current map version. Subsequent experiments cannot mutate the live containers through aliasing.
- `restore(snapshot)` replaces graph, values, observations, and version from an explicit snapshot and clears any distinction between old initial/estimate state. It is used as controlled state installation, not automatic error recovery.
- `commit_candidate(candidate)` first compares the candidate base version with the live map version. On equality it installs candidate state and increments the live version exactly once; on mismatch it throws without mutation, preventing stale concurrent repair.
- `contains(key)`, `estimate()`, and `graph()` choose or expose immutable internal state. `estimate()` returns optimized values when present and otherwise initial values; none of these accessors runs optimization.

### 7.16 `include/robot_mapping/diagnostic_coordinator.hpp`

`DiagnosticBatch` separates grouped new diagnostics, all observed landmarks, and the subset above the inconsistency threshold. `prepare` computes a batch without advancing cursors, making publication retryable. `published_size` reads a per-landmark cursor; `mark_published` explicitly sets it after successful publication.

### 7.17 `src/slam/diagnostic_coordinator.cpp`

- `prepare(backend,tags,prefit,threshold)` obtains current factor diagnostics, maps factor keys to landmark IDs, groups them in graph order, and records observed/inconsistent landmark sets using preserved prefit innovation where available. For each landmark it slices the group starting at that landmark's publication cursor; already acknowledged observations cannot drive a second sequential health update. It returns data only and deliberately leaves cursors unchanged.
- `published_size(id)` returns the stored count or zero for a never-published landmark.
- `mark_published(id,group_size)` assigns the supplied completed group size to the cursor. Normal callers pass the current group size after publication; the function itself does not enforce monotonicity.

### 7.18 `src/slam_backend.cpp`

This ROS node owns the live backend, active landmark epochs, guarded diagnostic references, calibration policy, and repair service.

- `SlamBackendNode()` declares all graph, noise, robust-loss, visibility, health-reference, and repair parameters; checks dimensions/ranges and supported enum strings; builds publishers, subscriptions, and the repair service; and constructs planner/coordinator objects from the validated policy. Startup fails on unsafe configuration rather than deferring it to a callback.
- `on_odom(message)` converts the ROS pose to planar form, advances `GraphUpdateCoordinator`, and publishes the current map odometry when a graph estimate is available.
- `publish_visibility(stamp)` iterates active landmark estimates, predicts each tag in the current camera frame, projects its center/area, computes incidence, and applies depth, image-bound, area, and angle gates. It publishes expectations—including negative visibility—so the health node can distinguish a likely miss from a tag that was not observable.
- `on_obs(message)` rejects observations before odometry or with malformed calibration. For a new tag it composes map/base, base/camera, and measured camera/tag to initialize the landmark. It selects the active epoch, derives bounded measurement sigmas from quality, computes innovation against a guarded reference before insertion, appends the observation/provenance, and conditionally updates the reference only for trustworthy residuals. At the configured cadence it optimizes, then publishes odometry, visibility, and incremental diagnostics.
- `on_repair(request,response)` passes the proposal through `RepairCoordinator`, copies the complete status/metrics to the service response, and changes active epoch/reference state only when the transaction reports a real commit. Rejections and shadow results therefore cannot alter association state.
- `publish_map_odometry(stamp)` reads the latest robot key from the best estimate, converts planar position/yaw to a ROS odometry message in the map frame, and publishes it; missing initialization is a no-op.
- `publish()` asks `DiagnosticCoordinator` for unpublished groups, derives independent viewpoint counts and neighbor inconsistency, reconstructs target pose candidates from anchor-only robot estimates, computes candidate/reference displacement and dispersion plus marginal summaries, publishes one diagnostic per new observation/group, and acknowledges exactly the emitted group size. The target is excluded from its own anchor solution to prevent circular diagnosis.
- `main(argc,argv)` initializes ROS, constructs the node (thereby validating configuration), spins callbacks, then performs orderly shutdown.

### 7.19 `include/robot_mapping/health_evidence.hpp`

This header defines pure causal-classification inputs, thresholds, and results. Keeping these functions free of ROS and mutable state makes edge cases reproducible in unit tests. `HealthEvidenceThresholds` is the validated policy, `DiagnosticSignals` is one diagnostic geometry snapshot, and `ClassifiedEvidence` reports both bounded feature values and categorical causal support.

### 7.20 `src/health_evidence.cpp`

- `classify_evidence(signals,thresholds)` tests residual, minimum viewpoints, minimum dispersion, and material translation-or-rotation. Exceptional innovation permits half-scale motion to qualify, but only above the stronger incoherent residual threshold. Coherence means dispersion below the configured maximum. Target-local displacement additionally requires neighbor inconsistency below the local ceiling; robot fault instead requires enough distinct inconsistent neighbors and the distributed inconsistency fraction. Only a supported causal outcome copies innovation or neighbor values into the returned evidence.
- `candidate_movement_score(...)` returns the larger of translation divided by its movement floor and rotation divided by its movement floor. It is a simple dimensionless material-motion score; causal geometry is checked separately.
- `candidate_dominates_peer_motion(target,peer,ratio)` returns true only when the target is at least one, the peer is strictly positive, the ratio exceeds one, and `target >= ratio × peer`. A zero peer does not satisfy this helper; callers handle missing peer evidence separately.
- `candidate_translation_spread(samples)` computes the 3-D centroid and returns the maximum Euclidean distance of any sample from it. Empty and singleton histories return zero; callers separately enforce history length.
- `observation_quality(margin,area)` computes the average of `margin/50` and `area/800`, then clamps it to `[0,1]`. It does not repair nonfinite inputs internally.
- `visibility_detection_probability(area,incidence)` clamps `area/400` to `[0,1]` and multiplies it by `max(0,cos(incidence))`. Large frontal tags therefore produce stronger expected-detection evidence.

### 7.21 `include/robot_mapping/landmark_health_model.hpp`

This file defines the five hidden states, their wire/index conversion, the five observable features, belief vector, flat parameter arrays, and the Bayesian model API. `index` and `wire_value` are constexpr casts with no runtime state. `predict` and `update_log_likelihood` are private so all public updates preserve normalization and numerical-safety rules.

### 7.22 `src/landmark_health_model.cpp`

- `LandmarkHealthModel(parameters)` requires exactly 25 transition, mean, and standard-deviation entries, rejects nonfinite/negative transition entries and nonfinite-or-nonpositive deviations, and stores the model. Emission means are consumed as supplied; transition row mass is checked by `predict` when used.
- `predict(probability)` multiplies belief by the transition matrix while normalizing each source row by its own sum. A row without positive mass throws. The result is the temporal prior for the next observation.
- `update_log_likelihood(belief,logL)` first predicts, adds `log(prior)` to each state's log likelihood, subtracts the maximum log weight, exponentiates, and normalizes. This log-sum-exp form avoids underflow when evidence strongly disfavors several states.
- `update(belief,evidence)` forms each state's log likelihood as the sum of independent Gaussian log densities for residual, quality, neighbor inconsistency, candidate dispersion, and detected flag, using the row-major configured means/deviations; it then delegates normalized Bayesian fusion to `update_log_likelihood`.
- `update_missed_detection(belief,p_detect,persistent)` clamps detection probability, assigns explicit state-dependent absence likelihoods, and uses the normal transition/update path. Before persistence it transfers all `MISSING` posterior mass to `OCCLUDED_OR_DEGRADED`; after persistence it transfers temporary mass to `MISSING`, enforcing the temporal distinction despite transition leakage.
- `most_likely(belief)` returns the enum at the largest posterior entry with deterministic first-index tie behavior.
- `entropy(belief)` sums `-p log p` over positive entries. Zero probabilities contribute zero, and the scalar measures uncertainty independently of the winning label.

### 7.23 `include/robot_mapping/health_state_machine.hpp`

This file separates temporal bookkeeping from Bayesian inference. `LandmarkHealthState` holds belief, counters, proposal suppression, and timestamps. `MissPolicy` defines ordinary/post-repair grace and update cadence. The class owns per-ID states plus observation, miss-update, and post-repair clocks so simulation timestamps—not callback wall time—control behavior.

### 7.24 `src/health_state_machine.cpp`

- `HealthStateMachine(policy)` requires miss confirmation of at least two, nonnegative ordinary grace, post-repair grace no shorter than ordinary grace, and a positive update period.
- `state(id)` returns the existing state or value-initializes one; this is the only lookup that creates landmarks.
- `find(id)` performs a noncreating lookup and returns null when no evidence state exists.
- `observe(id,time)` records the latest observation timestamp. If a post-repair marker exists and the detection is later than the repair instant, it removes that special marker; ordinary grace is then measured from this detection.
- `register_expected_miss(id,time)` suppresses events inside post-repair grace, then ordinary grace when an observation exists, and finally the miss update period. An accepted event records its timestamp and increments the streak, but returns mutable state only once confirmation count is reached. It can create state for a never-observed ID; upstream visibility logic decides whether that expected ID is meaningful.
- `clear_misses(id)` returns the completed streak and resets it to zero, allowing a detection message to report how long the preceding absence lasted.
- `allow_new_proposal(id)` clears `proposal_emitted` after a validation rejection; belief and evidence histories remain intact so retry needs new qualifying evidence rather than amnesia.
- `commit_repair(id,time)` erases the entire health state and miss-update clock and records repair time as a new grace origin. The next state lookup creates a fresh default belief.

### 7.25 `src/landmark_health_estimator.cpp`

This ROS node joins pure classification, probabilistic belief, temporal memory, and proposal lifecycle while never mutating the map.

- `LandmarkHealthEstimator()` declares all thresholds and matrix parameters, validates individual ranges and required orderings, constructs `LandmarkHealthModel` and `HealthStateMachine`, then wires observation, diagnostic, visibility, and repair-status subscriptions plus health/proposal publishers. It rejects logically contradictory policy such as robot-fault consensus below the local-fault ceiling.
- `quality(observation)` forwards detector margin and projected area to the bounded quality helper.
- `detection_probability(visibility)` forwards predicted area/incidence to the visibility helper.
- `stamp_seconds(stamp)` converts integer seconds and nanoseconds to one simulation-time scalar used consistently by rate limits.
- `consider_miss(visibility)` ignores visible/not-expected or duplicate events and invokes `update_miss` only for a genuine expected-but-undetected landmark.
- `update(diagnostic)` resets cross-run/version histories when identity boundaries change, rate-limits evidence, constructs `DiagnosticSignals`, calls causal classification, and updates candidate/peer memories. It tests target dominance, stable-candidate fallback, and moved-latch conditions before building Bayesian evidence; updates and publishes belief; then applies temporal confirmation, materiality, boundary, observation, anchor, viewpoint, and suppression gates. Only after all gates pass does it call `publish_proposal` and mark the proposal outstanding.
- `update_miss(visibility)` asks the state machine whether this timestamp may count, applies visibility-conditioned missed-detection Bayes evidence, distinguishes confirmation from persistent-missing count, and publishes the resulting missing or degraded classification. Unsupported/too-frequent misses do not alter belief.
- `publish_health(...)` serializes run/map/landmark identity, current evidence fields, causal flags, and the belief produced by `fill_belief`, keeping labels and posterior from the same update.
- `fill_belief(message,state)` writes all five probabilities, argmax wire label, entropy, and observation/miss counters. It performs serialization only and does not update the model.
- `publish_proposal(id,state,diagnostic)` selects the last trustworthy healthy boundary, gathers only post-boundary target observations, filters healthy anchors and anchor-supported viewpoints, reconstructs the robust proposed pose, and rechecks minimum support. It publishes the frozen reference/proposed poses and exact evidence IDs so the planner can reproduce the selection.
- Repair-status handling (the completion callback/lambda owned by the constructor) matches status to landmark: committed repairs call `commit_repair` and clear causal memories; rejected validation calls `allow_new_proposal`; intermediate/shadow states do not masquerade as mutation.
- `main(argc,argv)` initializes ROS, spins the estimator, and shuts down.

### 7.26 `include/robot_mapping/repair_observation_selection.hpp`

`RepairObservationSelection` returns both a reduced fit request and the exact held-out observation/viewpoint sets. `select_repair_observations` is deterministic so identical snapshots and requests yield identical scientific partitions regardless of hash iteration order.

### 7.27 `src/repair/repair_observation_selection.cpp`

- Internal pose-distance helpers compare candidate robot viewpoints by translation norm and relative rotation angle. An observation qualifies as independent when either configured separation clears the threshold.
- `select_repair_observations(snapshot,request,min_count,min_translation,min_rotation)` resolves requested IDs against preserved records, rejects duplicates/missing IDs, sorts records by timestamp then stable ID, and scans chronologically to select geometrically separated holdouts, preferring viewpoints supported by the supplied anchor-conditioned pose set. It removes held-out IDs from `fit_request.observation_ids` and returns exact ID and pose-index sets. If fewer than the required independent viewpoints exist, it returns the actual smaller set; downstream validation marks support false instead of manufacturing an error value.

### 7.28 `include/robot_mapping/repair_planner.hpp`

`RepairPlanRequest` is the immutable diagnosis evidence: target/epoch, proposed and reference poses, selected observations, adjustable robot poses, and anchors. `RepairPlan` preserves baseline/candidate snapshots plus every hypothesis, solver, holdout, covariance, boundary, and drift result used by the transaction. `RepairPlannerOptions` defines the experiment. `validate_repair_planner_options` centralizes policy checking; the constructor stores only validated policy; `create` performs an isolated experiment and never commits it.

### 7.29 `include/robot_mapping/repair_scoring.hpp`

This header separates scientific measurements from candidate construction. `HeldOutError` carries both whitened objective and directly interpretable pixel RMSE plus actual count. `robust_pose_mean`, `hypothesis`, `held_out`, and `boundary_error_increase` are static because they depend only on explicit snapshots/requests and do not own planner state.

### 7.30 `src/repair/repair_planner.cpp`

- `anchor_conditioned_robot_pose(...)` gathers observations of healthy reference anchors at a robot pose, combines each known map-anchor and measured camera-anchor transform to infer map/base candidates, and robustly averages them. It returns unsupported when anchors cannot independently constrain that viewpoint.
- `RepairScoring::robust_pose_mean(poses)` initializes from a deterministic pose, repeatedly maps each relative pose into the SE(3) tangent, assigns a decreasing robust weight to large norms, averages weighted tangents, and retracts the update until convergence. Empty input is rejected; the group iteration avoids invalid componentwise quaternion averaging.
- `RepairScoring::hypothesis(snapshot,request,camera_hypothesis,corner_sigma,robot_sigma,out)` constructs a temporary corner graph using only fit observations. Robot variables receive tight conditioning priors. In landmark mode the landmark can move while camera correction is fixed; in camera mode the landmark/reference is fixed while one shared correction moves. It tries deterministic planar yaw initializations, runs LM for each finite basin, retains the smallest objective even if a later start fails, and optionally returns the winning landmark pose. Comparing these scores on identical pixels tests cause rather than mere fit.
- `RepairScoring::held_out(snapshot,request,ids,key,sigma)` does no optimization. It projects every named held-out record using the supplied candidate values, accumulates whitened objective and raw squared pixel residuals, and returns their count and RMSE. Missing calibration/key/ID or zero count remains unsupported/nonfinite so the gate fails closed.
- `RepairScoring::boundary_error_increase(before,after,adjustable)` finds factors crossing from adjustable to fixed keys, evaluates the same factors in both snapshots, and sums only the increase in error. Improvements cannot cancel damage on another boundary factor.
- `create_candidate(...)` dispatches exactly one supported history strategy—new epoch, global epoch optimization, overwrite, or discard/remap—and returns the candidate plus repaired key/epoch semantics. Unknown strings are rejected rather than defaulted.
- `validate_repair_planner_options(options)` checks finiteness and safe ranges for sigmas, ratios, RMSE, viewpoint thresholds, factor fraction, and holdout count; it also validates the strategy/region-policy enums and incompatible combinations.
- `RepairPlanner(options)` invokes the validator once and stores the result.
- `RepairPlanner::create(backend,request)` snapshots the live backend; validates target, epoch, anchors, and observation support; partitions fit/holdout data; reconstructs the independent proposal; and evaluates landmark versus camera hypotheses. It creates a candidate, builds adjustable keys according to observation-induced, temporal, connected, or global policy under the factor budget, excludes holdouts, runs matched local and global-oracle optimizations, and computes comparable training errors. Finally it evaluates untouched pixels before/after, marginal covariance, boundary damage, and RMS drift of all nonadjustable states, records whether an epoch is created and whether every measurement is supported, and returns the plan without touching the live graph.

### 7.31 `include/robot_mapping/repair_transaction.hpp`

`RepairEvidence` reduces planner/diagnostic output to facts required by the final safety gate. `RepairValidation` distinguishes acceptance, exact reason, and rollback/no-mutation verification. `commit_repair` is the narrow mutation API: it either passes every gate and delegates an atomic versioned commit or returns a precise rejection with live state unchanged.

### 7.32 `src/repair/repair_transaction.cpp`

- `commit_repair(live,baseline,candidate,evidence)` checks, in order: stale diagnosis/version, minimum anchors, anchor-supported viewpoints, movement-hypothesis victory, covariance, held-out validation, finite/bounded translation and rotation, candidate version/nonempty graph/nonempty values, and—when required—an added epoch value. It then requires a finite candidate objective and calls `commit_candidate`. Rejection records rollback by comparing live version and graph size with the baseline; the function neither optimizes nor reinterprets evidence.

### 7.33 `include/robot_mapping/repair_coordinator.hpp`

`CoordinatedRepair` packages the wire status, full immutable plan, and acceptance bit. The inline `RepairCoordinator` constructor stores references to the one live backend and planner plus mutation mode. `execute` is the service-layer orchestration function described with its implementation.

### 7.34 `src/repair/repair_coordinator.cpp`

- `RepairCoordinator::execute(proposal)` validates proposal vector lengths and converts the wire message into a `RepairPlanRequest`; invokes planner creation while timing it; converts plan results and configured limits into `RepairEvidence`; and either runs the transaction or emits the deliberate shadow-mode rejection. It catches planner/validation exceptions as explicit failure reasons, measures transaction time separately, and copies actual hypothesis, optimization, holdout, covariance, drift, boundary, affected-ID, strategy, and epoch fields into `RepairStatus`. `accepted` is true only for a committed mutation, not merely a successful plan.

### 7.35 `src/localized_repair_manager.cpp`

- `LocalizedRepairManager()` declares mutation mode plus region/strategy status metadata, creates the commit client and status publisher, and subscribes to health and proposals. The health callback caches each landmark's latest wire state; no graph data is owned locally.
- `handle(proposal)` requires cached state `MOVED` and enabled local mutation. On failure it publishes a local rejection. Otherwise it places the proposal unchanged in a `CommitRepair` request, sends it asynchronously, replaces the returned timestamp with manager time, and republishes it. Service availability and future exceptions are not handled here and remain ROS client failure behavior.
- `publish_rejection(proposal,reason)` creates a schema-v2 rejection with run/proposal/snapshot/version identity, configured region/strategy, affected IDs, exact reason, and `rollback_verified=true`. Unassigned metric fields retain message defaults and are not measurements.
- `main(argc,argv)` initializes ROS, spins the manager, destroys it, and shuts down.

### 7.36 `src/gnn_health_node.py`

This Python node is a read-only shadow comparator: it may publish predictions and analysis but has no proposal or repair client.

- `safe(value)` converts to float and returns zero for nonfinite input, preventing NaN propagation into a learned model while leaving the downstream quality flags able to record bad source data.
- `Model.__init__(path)` reads the JSON bytes, hashes them for audit identity, checks schema version plus exact class/feature lists, and converts normalization, weight, and optional decision-bias arrays to NumPy. It explicitly validates only the decision-bias shape; missing or incompatible normalization/weight shapes fail later through indexing or NumPy matrix operations.
- `Model.linear(x,name)` computes `x @ Wᵀ + b` using the named arrays. Activation and dimension failure behavior belong to `predict`/NumPy.
- `Model.predict(x,adjacency)` tiles normalization statistics for temporal inputs, normalizes `x`, and runs either one hidden MLP layer or two GraphSAGE hidden stages. GraphSAGE averages self-inclusive adjacency messages; the `_global` architecture also concatenates batch-wide means. ReLU follows hidden layers, calibration bias shifts output logits, and max-shifted softmax returns row probabilities.
- `GnnHealthNode.__init__()` requires the `model_artifact` parameter, loads `Model`, obtains history size from the artifact, initializes per-landmark caches/counters, and wires four subscriptions plus learned-health and audit publishers.
- `observation(message)` computes quality as the minimum of bounded detector margin, area, and visible fraction; updates consecutive low-quality count; and resets visibility misses for that landmark.
- `visibility(message)` acts only when observation is expected, increments misses, and—at most once per second—reruns inference as `detected=False` using the last cached diagnostic.
- `classical_health(message)` caches only the integer baseline state for later agreement reporting.
- `features(message,detected)` returns the 17 raw features in `BASE_FEATURES` order: log residual, cached quality, neighbor fraction, log dispersion, detection bit, log counts/viewpoints/misses/low-quality streak, marginal-valid bit, and six log diagonal covariance terms. Model normalization occurs later in `predict`.
- `temporal(id,vector)` left-pads short history with the earliest available vector (or the current vector), concatenates exactly `history_size` vectors, appends the current base-plus-derived vector to the per-ID deque, and returns the flattened temporal input.
- `derived(id,vector,snapshot)` calculates neighbor aggregates, target-versus-neighbor contrasts, and temporal features from a frozen cache snapshot. Using a snapshot prevents callback update order from changing features within one inference.
- `diagnostic(message)` converts the ROS timestamp and invokes `infer(...,detected=True)`; it is the primary callback adapter.
- `infer(message,timestamp,detected)` builds the target plus cached covisible-node batch, computes derived and temporal input, and creates a star adjacency centered on the target. It runs the model, drops nonfinite output, publishes learned belief, then estimates feature attribution by replacing each feature with its training mean and neighbor attribution by deleting one star edge. The audit includes the three strongest of each, classical agreement when available, model hash, and inference time. It does not reset caches on run/map changes and never emits a repair proposal.
- `main()` initializes `rclpy`, constructs and spins the node, then destroys it and shuts down in `finally`-style lifecycle order.

### 7.37 `test/test_landmark_health_model.cpp`

- `test_parameters()` returns a small valid, deterministic 5×5 transition/emission model shared by tests; individual tests alter only the parameter under examination.
- The model tests feed controlled feature vectors through `update`, `update_missed_detection`, `most_likely`, and `entropy`, checking normalization and expected state direction rather than only process completion.
- The causal tests construct `DiagnosticSignals` around every threshold boundary and verify local movement, distributed robot fault, sparse-neighbor, incoherent-candidate, peer-dominance, stable-spread, and material rotation/translation algorithms.
- The state-machine tests advance explicit simulation timestamps to verify grace, cadence, persistence, rejection retry, and post-repair reset. This makes timing tests independent of host speed.

### 7.38 `test/test_gtsam_backend.cpp`

- `map_base(pose)` is the test-only planar-to-SE(3) lift used to construct exact expected transforms.
- Factor tests synthesize geometrically exact observations, assert near-zero residuals, compare analytical interfaces to numerical derivatives, and exercise behind-camera failure. This catches transform direction and tangent-order regressions.
- Backend tests build small pose/landmark graphs and verify key construction, robust-model selection, optimization error reduction, diagnostics, marginals, immutable snapshots, and versioned commit semantics.
- Repair tests create timestamped/calibrated observation records, verify deterministic independent holdout, all candidate history strategies and region policies, comparable local/global solves, hypothesis discrimination, unsupported validation behavior, every transaction rejection gate, shadow nonmutation, and one independently validated epoch acceptance.

## 8. Operational invariants and failure interpretation

1. A process exit of zero means software execution completed; it does not prove localization or repair success. Use residual, held-out pixels, covariance, drift, and transaction state.
2. `N/A` held-out or covariance is unsupported validation, not zero error and not a pass.
3. A `MOVED` health state is not a committed repair. Track proposal, planner, transaction, and map-version states separately.
4. A transaction rejection preserves the live graph. A stale epoch/version is concurrency protection; a camera-hypothesis or held-out rejection is scientific evidence against that proposal.
5. Shadow mode is the publication-safe default: it generates all measurements but deliberately performs no mutation.
6. Landmark epochs preserve pre-change history. Reassign only observations that belong to the new physical pose.
7. Run ID and map version delimit temporal evidence. Never compare causal memories across either boundary.

## 9. How to extend or debug safely

When adding a factor, define its coordinate/tangent convention explicitly, validate dimensions/noise, preserve enough source data in `ObservationFactorRecord`, and test zero residual plus numerical Jacobians. When adding a health feature, update emission dimensions, configuration, model validation, message interpretation, and deterministic unit tests together. When adding a repair strategy or region policy, update option validation, candidate construction, locality metrics, and transaction tests; do not bypass held-out selection.

For an unexpected result, inspect in order: raw observation/calibration; prefit innovation and guarded reference; independent viewpoint and neighbor evidence; posterior and latch/proposal state; held-out selection; competing hypothesis scores; local/global comparable errors; held-out pixel RMSE; covariance/boundary/drift; transaction reason; and candidate/live map versions. Preserve the snapshot, observation IDs, config files, bags, CSVs, and logs so the conclusion can be reproduced.

## 10. Zero-context reading guide and dependency boundary

A reader should use this order: Sections 1–3 for intent and runtime flow; Section 2 for frames and graph keys; Section 11 below for vocabulary; Section 12 for ROS wiring; Section 13 for state ownership; Section 14 for complete event traces; Section 7 when changing a particular function; and Sections 8–9 when interpreting or debugging results.

This document is self-contained for code under this `mapping/` directory, but three dependencies define primitives rather than mapping policy:

- ROS 2 supplies nodes, topics, services, timestamps, executor ordering, parameters, and message transport. Default `rclcpp::spin`/`rclpy.spin` usage here is single-node callback execution; the code does not add explicit locks.
- `robot_interfaces` supplies message/service field declarations. That package is outside this directory. Section 12 documents every field this package reads or writes, which is sufficient to understand local behavior, but the authoritative serialization schema remains in `robot_interfaces`.
- GTSAM supplies SE(2)/SE(3) geometry, nonlinear factors, robust noise wrappers, Levenberg–Marquardt, numerical derivatives, marginals, and symbol keys. This package defines which variables/factors are built and how results are gated; it does not reimplement GTSAM's solver internals.

Generated `src/__pycache__/gnn_health_node.cpython-314.pyc` is interpreter output, not maintained behavior. It should not be read, edited, installed as source, or counted as an undocumented file. `DOC.md` itself is this guide. Files above `mapping/` may launch these nodes or provide experiments, but they are not part of the implementation documented here.

## 11. Terminology and invariants

| Term | Exact local meaning |
|---|---|
| map frame | Fixed world frame in which robot and landmark graph values are estimated. |
| base frame | Planar robot body frame. Graph state is `(x,y,yaw)` only. |
| camera frame | Optical frame reached by composing fixed `base_camera` onto map-to-base. |
| tag/landmark | A rigid 6-DoF fiducial pose. The terms are synonymous in this package. |
| observation | One camera-to-tag pose plus covariance, raw corners, calibration, quality, timestamp, and stable ID. |
| factor | A residual term in the nonlinear objective. Observation records point back to factor indices. |
| innovation | Pre-fit disagreement with the guarded epoch reference, whitened by observation sigmas; it is computed before joint optimization can redistribute error. |
| optimized residual | Factor disagreement at current graph values; useful for fit diagnostics but not interchangeable with pre-fit innovation. |
| viewpoint | A robot pose index. Repair holdouts additionally require configured translation or rotation separation. |
| neighbor | Another covisible landmark used to decide whether inconsistency is target-local or shared through robot/camera state. |
| anchor | A covisible landmark currently believed healthy, with a preserved reference pose, used to reconstruct robot pose independently of the suspect tag. |
| guarded reference | Per-epoch landmark baseline initialized by warm-up averaging and later updated only by already-consistent observations. |
| candidate pose | Map-to-tag pose independently reconstructed from an observation and an anchor-conditioned robot pose. |
| epoch | Physical-pose generation of a landmark. Epoch zero uses `l(id)`; later generations use packed `e(epoch,id)` keys. |
| baseline | Snapshot of live graph state before a repair experiment. |
| candidate | Isolated snapshot after applying one proposed history strategy and optimization. It is not live until committed. |
| local solve | Optimization of selected adjustable keys with fixed boundary keys strongly conditioned. |
| global oracle | Comparison solve with broader adjustability, used as a benchmark rather than direct permission to mutate. |
| holdout | Chronologically/geometrically selected observations excluded from fit and oracle, then used for independent pixel validation. |
| shadow mode | Full diagnosis/measurement without graph mutation. Both manager and backend default to mutation disabled. |
| map version | Monotonic optimistic-concurrency counter. A candidate based on a different current version is stale. |
| snapshot ID | Monotonic backend identifier for a copied state. It aids provenance; freshness is enforced by map version. |
| supported | The required event and measurement occurred and produced a valid number. Unsupported is not equivalent to zero. |

Transform notation is directional. `A.compose(B)` means apply transform A then B, and `A.between(B)` gives the transform from A's frame to B's frame. Thus `map_base.compose(base_camera)` is map-to-camera, and `.between(map_tag)` predicts camera-to-tag. Pose3 Logmap is GTSAM rotation-first internally; observation residuals reorder it to translation-first before whitening. Code comparing a raw Logmap directly, such as transaction delta norms, explicitly uses its head/tail according to that local call site.

## 12. ROS interface contract

### 12.1 Topic and service wiring

| Name | Type | Producer here | Consumer here | Trigger and purpose |
|---|---|---|---|---|
| `odom` | `nav_msgs/Odometry` | external | `slam_backend` | Each message adds the initial prior or next relative robot edge and triggers visibility publication. |
| `landmark_observations` | `LandmarkObservation` | external detector | backend, estimator cache, GNN | Adds a graph factor; separately records observation timing/quality; resets learned miss counters. |
| `map_odom` | `nav_msgs/Odometry` | backend | external | Latest optimized planar robot estimate in map frame. |
| `graph_diagnostics` | `GraphDiagnostic` | backend | estimator, GNN | Incremental per-landmark causal geometry and provenance. Drives detected health inference. |
| `visibility_expectations` | `VisibilityExpectation` | backend | estimator, GNN | Says whether geometry predicts detection. Expected events can drive rate-limited absence inference. |
| `landmark_health` | `LandmarkHealth` | estimator | repair manager | Safety-critical Bayesian/causal state; manager caches the latest label. |
| `bayesian_landmark_health` | `LandmarkHealth` | external/remapped estimator output | GNN | Optional classical label used only for learned-model agreement audit. Topic name differs from estimator's literal `landmark_health`, so launch/remapping must connect it. |
| `repair_proposals` | `RepairProposal` | estimator | repair manager | Frozen target, epoch, boundary observations, anchors, and source version after all proposal gates. |
| `commit_landmark_repair` | `CommitRepair` service | backend server | manager client | Runs planner and transaction synchronously in backend callback context. Request contains a proposal; response contains status. |
| `repair_status` | `RepairStatus` | manager | estimator | Rejection re-enables later proposals except the special existing-epoch case; commit resets repaired health state. |
| `gnn_landmark_health` | `LandmarkHealth` | GNN | external evaluation | Learned shadow prediction; never consumed by repair code here. |
| `gnn_health_audit` | `LearnedLandmarkHealth` | GNN | external evaluation | Model identity, perturbation attributions, agreement, and runtime. |

Queue depths are policy against bursts, not evidence windows: backend subscriptions use 50 odometry/100 observations; estimator uses 50 observation/diagnostic/visibility and 10 status; manager uses 20 health/10 proposal; GNN uses 50 diagnostic/observation/visibility and 20 classical health. Publishers use the depths visible in their constructors. No custom QoS durability or reliability is specified, so ROS defaults apply.

### 12.2 Fields consumed from external messages

- Odometry: `pose.pose` becomes Pose2; `header.stamp` timestamps visibility. Twist and covariance are ignored.
- Landmark observation: `id`, `observation_id`, `relative_pose`, diagonal entries of the 6×6 `covariance`, eight `image_corners`, 3×3 `camera_matrix`, five `distortion_coefficients`, `tag_size`, `detection_margin`, `projected_area`, `visible_fraction`, and `timestamp`. Invalid/nonpositive covariance diagonals fall back per component to `[.08,.08,.12,.08,.08,.05]`.
- Visibility expectation: run/landmark/map identity, `observation_expected`, projected area, incidence, pose index, and timestamp. The estimator only invokes miss consideration when expected is true.
- Repair proposal: run/proposal/source identity, target ID/epoch, old/proposed pose, observation/factor IDs, adjustable pose indices, anchor IDs/reference poses, and anchor-supported viewpoint count.

### 12.3 Important produced-field semantics

- Graph diagnostics carry the guarded-reference innovation, candidate/reference change, candidate dispersion, neighbor fractions/counts, independent viewpoints, covariance validity/value, exact observation/factor/pose provenance, anchor observations, reference/candidate poses, snapshot ID, and map version. Values refer to one backend publication state.
- Landmark health carries five probabilities in enum order, argmax label, healthy probability, entropy, evidence counts, source snapshot/version, and a human-readable transition reason. A message from the miss path has no diagnostic snapshot ID assigned by that callback.
- Repair status uses `COMMITTED` only after live backend mutation. `REJECTED` covers shadow mode, stale input, unsupported validation, scientific gate failure, structural candidate failure, and local manager rejection; `detail` is required to distinguish them. Default numeric message fields are not automatically measurements.

## 13. State ownership and lifetime

| Owner | Mutable state | Created/advanced | Reset/invalidated |
|---|---|---|---|
| `GraphUpdateCoordinator` | current absolute odometry pose, pose index, initialized flag | every accepted odometry | node restart only |
| `GtsamBackend` | graph, initial/optimized values, observation records, map version, snapshot counter | factor addition, optimization, commit | explicit restore or node restart; commit replaces graph and increments version |
| `SlamBackendNode` | active epoch/key maps, tag-key lookup, guarded references/counts, prefit innovations, publish cursors | observations, repair commit, diagnostic publication | node restart; selected epoch/reference changes on commit |
| `DiagnosticCoordinator` | published group size per landmark | after successful diagnostic publication | node restart only |
| `HealthStateMachine` | per-landmark belief/counters/proposal flag and miss clocks | observation, accepted expected miss, diagnostic update | committed repair erases landmark state; node restart erases all |
| `LandmarkHealthEstimator` | observation cache, peer/candidate histories, stable and causal streaks, moved latch, consensus run/version | observation and diagnostic callbacks | some consensus histories reset when run/version changes; repaired causal/latch state clears on commit |
| `LocalizedRepairManager` | latest health label per ID | health messages | node restart; there is no timestamp/version expiry in this cache |
| `GnnHealthNode` | raw/latest features, temporal histories, quality/miss streaks, cached diagnostics/classical labels | all four input callbacks | node restart only; this implementation does not clear on run/map change |

There are three different “current pose” notions: raw cached odometry in `GraphUpdateCoordinator`, best optimized graph values in `GtsamBackend::estimate`, and anchor-conditioned robot poses reconstructed during diagnosis/repair. They serve propagation, mapping, and causal validation respectively and must not be substituted casually.

Likewise, there are three landmark poses: live optimized graph value, guarded healthy reference, and independently reconstructed candidate. Movement is supported by disagreement between reference and repeatable candidate geometry, while repair scoring tests whether candidate geometry generalizes to held-out pixels.

## 14. Complete event traces

### 14.1 First odometry and first tag

1. First odometry becomes graph key `x0` with a prior; the coordinator caches its absolute Pose2.
2. Visibility produces nothing until an active tag exists.
3. The first observation lifts current map/base, composes fixed base/camera and measured camera/tag, and inserts `l(id)` at that map pose.
4. The same observation is added as a tag factor. Its raw/calibration fields become an observation record; the initial guarded reference and warm-up count are created.
5. Optimization and diagnostic publication both occur only when the global accepted-observation counter reaches `optimize_every_observations`; intervening observations remain queued in the graph until that batch boundary.
6. The health estimator has independently cached the raw observation. When its diagnostic arrives, it updates belief and publishes health.

### 14.2 Ordinary healthy continuation

1. New odometry adds a relative edge from the previous graph pose.
2. A tag observation computes prefit innovation against the guarded reference before factor insertion.
3. During warm-up, the reference follows a running SE(3) mean. After warm-up, it moves only when innovation is at or below the candidate residual threshold, using configured gain.
4. Diagnostics group only newly appended target factors beyond the publication cursor. Consistent innovation leaves the landmark outside the inconsistent set.
5. Health prediction applies state persistence, Gaussian emission update favors healthy evidence, moved streak/latch do not qualify, and no proposal is sent.

### 14.3 Suspected moved landmark

1. Abrupt tag displacement increases prefit innovation while the guarded reference refuses the high-residual update.
2. Backend diagnostics reconstruct candidate tag poses using robot poses inferred from healthy anchors, count independent robot-pose indices, measure candidate dispersion/change, and compare covisible landmark inconsistency.
3. Pure causal classification requires residual, viewpoints, dispersion/material motion, and local neighbor pattern. Peer memories ensure the target motion dominates other recently inconsistent tags; stable history can provide a fallback for small repeatable change.
4. Bayesian update consumes only supported innovation/neighbor evidence, not every raw high number. Repeated qualifying updates increase moved posterior and consecutive causal count; confirmed movement is latched.
5. Proposal eligibility additionally requires confirmation, larger repair materiality, enough post-boundary target observations, two healthy anchors, three anchor-supported viewpoints, and no outstanding proposal.

### 14.4 Expected miss

1. Every odometry callback predicts each active tag from raw current map/base plus fixed camera transform and the latest snapshot landmark value.
2. A visibility message is “expected” only after depth, projected area, incidence, and normalized image-bound checks.
3. The estimator suppresses expected misses during grace and cadence windows. Before confirmation count, the state machine increments the streak but returns no belief-update pointer.
4. At and after confirmation, visibility-conditioned Bayes updates force absence mass into temporary degradation. At persistence count they instead consolidate it into `MISSING`.
5. A real observation records detection time and `clear_misses` resets the streak during detected update processing.

### 14.5 Repair experiment and commit

1. The estimator freezes the last credible healthy timestamp. It selects later target observation IDs, with a narrowly defined high-residual boundary exception, and includes exact adjustable pose indices plus healthy anchors.
2. The manager rejects unless its cached latest label is `MOVED` and its mutation switch is enabled. Otherwise it forwards the proposal unchanged.
3. The backend coordinator rejects disabled mutation, stale source version, or negative ID before planning.
4. Planner snapshots live state, deterministically removes independent chronological holdouts from fit data, and compares landmark-motion versus shared-camera-correction hypotheses on identical corner factors.
5. It constructs the configured candidate history, selects a bounded adjustable region, excludes holdouts from both local and oracle fits, and solves candidate variants.
6. It measures comparable training objectives, untouched pixel error/RMSE, marginal covariance validity, cross-boundary error increase, and supposedly unaffected-state drift.
7. Transaction applies its fixed gates and calls versioned `commit_candidate` only if all pass. Map version increments once.
8. Backend updates active epoch and guarded reference only for accepted commit. Manager republishes status. Estimator erases repaired belief/latch state and begins post-repair miss grace.

### 14.6 Rejection meanings

- “graph mutation disabled” is an operating mode, not evidence that the proposal geometry was bad. At coordinator level it prevents planning entirely.
- “stale” means optimistic concurrency protection: the live map advanced since evidence/snapshot creation.
- Camera-hypothesis rejection means the same training pixels do not uniquely support landmark motion over shared camera/robot correction.
- Held-out rejection means the candidate failed independent generalization or support; it is stronger evidence than live objective alone.
- Covariance, nonfinite objective, graph-shape, boundary, or drift failures are estimator/evaluator/safety failures and should be reported separately from incorrect diagnosis.
- Manager-local “landmark is not MOVED” reflects its latest cached health label, which has no local version-expiry check.

## 15. Coverage and verification checklist

The maintained implementation inventory is 38 files: `CMakeLists.txt`, `package.xml`, two YAML files, 15 public headers, 17 implementation files including Python, and two tests. Section 7 contains one subsection for every one of them. Generated bytecode is explicitly excluded in Section 10.

Before treating this guide as synchronized after a code change, verify all of the following:

1. Every new/renamed file appears in Section 7 and the inventory count above is updated.
2. Every declared or file-local callable has an algorithm entry describing inputs, branch/gate order, mutation, and output/failure behavior.
3. Every added ROS publisher, subscriber, service, client, or topic remap appears in Section 12.
4. Every parameter appears either in Section 4.1 or the owning per-file constructor description, including default-versus-YAML distinction.
5. Every new mutable cache appears in Section 13 with reset behavior.
6. Every new repair acceptance criterion appears in the trace and rejection taxonomy, with unsupported data distinguished from numeric zero.
7. Unit tests cover conventions and threshold boundaries; Gazebo result-producing runs are appended to `notes/gazebo-failure-log.md` under the repository instructions.
