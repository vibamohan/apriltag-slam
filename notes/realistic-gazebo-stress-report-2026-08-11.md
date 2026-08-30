# Realistic Gazebo stress and publication-readiness report

Date: 2026-08-11

## Executive conclusion

The implementation is **not publication-ready as an evaluated research
result**. It is ready for a methods/protocol draft and for a focused development
cycle.

The strongest result is a successful noisy-camera, 30-degree landmark-rotation
repair with two anchors, six supported viewpoints, a `0.04406749802353393 m`
post-repair error, positive `0.33928552602399054 m` localization recovery, and
zero false repairs. The broader frozen stress matrix detected only `2/6` events
and committed only `1/2` expected repairs. Occlusion, partial degradation,
robot-pose fault, and sparse open-room movement were missed.

## Frozen stress matrix

All six scenarios were written and schema-validated before execution. Every
trial used graph mutation enabled, one untouched seed, and no outcome-driven
tuning. Full bags, manifests, features, CSVs, plots, and logs are preserved.

| Scene and condition | Result | Diagnosis | Repair/safety | Key evidence |
|---|---:|---:|---:|---|
| Bright open room, tag translated `0.20 m` | FAIL | `0/1` | `0` proposals; repair N/A | Tag viewpoints `1`; anchors N/A; event unsupported by the trajectory |
| Bright open room, temporary occlusion | FAIL | `0/1` | `0` false repairs | No unhealthy decision row and no geometric viewpoint support |
| Cluttered office, partial occlusion, noise `0.008` | FAIL | `0/1` | `0` false repairs | All `27` degraded rows predicted healthy; raw degraded recall `0.0` |
| Cluttered office, odometry fault `(0.35,-0.10,0.12)` | FAIL | `0/1` | `0` false repairs | All `125` robot-fault rows predicted healthy; landmark RMSE is unsupported because the fixture emitted invalid tag-0 truth |
| Noisy-camera warehouse, tag rotated `30 degrees`, noise `0.020` | PARTIAL | `1/1` | `1` proposal and commit; `0` false repairs | Post-error `0.04406749802353393 m`; recovery `+0.33928552602399054 m`; one supported healthy->moved error |
| Corridor, tag permanently removed | PASS | `1/1` | Correctly no proposal; `0` false repairs | Missing recall `0.9444444444444444`; latency `3.3000000000000007 s` |

Artifacts:

- `results/20260811_164123_custom/`
- `results/20260811_164229_custom/`
- `results/20260811_164337_custom/`
- `results/20260811_164447_custom/`
- `results/20260811_164554_custom/`
- `results/20260811_164707_custom/`
- Exact append-only interpretations: `notes/gazebo-failure-log.md`

## Aggregate interpretation

- Event-level correct detection: `2/6 = 0.3333333333333333`.
- Expected movement repairs committed: `1/2 = 0.5`.
- Committed repairs below `0.10 m`: `1/1`.
- Committed repairs with positive map-aware recovery: `1/1`.
- False repairs: `0/6` trials.
- Trajectory/safety preflight: `5/6`; the deliberate robot-fault trial exceeded
  the raw-odometry threshold with a measured maximum of
  `0.3769852461117241 m`.
- Across decision rows that existed, unhealthy-binary counts were TP `24`, FN
  `154`, FP `1`, TN `675`: precision `0.96`, recall
  `0.1348314606741573`, and F1 `0.23645320197044334`. This pooled statistic
  still omits the open-room events that produced no unhealthy truth rows.

The current “supported classification” metric is unsuitable as a primary
five-class headline. It requires geometrically distinct successful
observations, so missing, fully occluded, and shared robot-fault events can be
excluded precisely when detection fails. The perfect supported scores in those
trials therefore measure a selected healthy subset, not classifier success.
The robot-fault run also contained a fixture error: a nonnegative affected tag
ID with no tag pose caused invalid tag-0 ground truth. Its missed diagnosis is
valid, but its aggregate landmark RMSE is excluded from interpretation; see the
dated correction in the append-only Gazebo log.

## Lighting and realism limits

The worlds provide fixed but different diffuse illumination: open room `1.0`,
noisy-camera warehouse `0.9`, corridor `0.8`, and cluttered office `0.65`.
These trials do **not** isolate lighting because geometry, trajectory, event
type, and sometimes camera noise change simultaneously. Camera noise is not a
substitute for exposure, shadows, glare, motion blur, or a calibrated low-light
camera model. No causal lighting-robustness claim is supported.

The study is also simulation-only, with one robot, one camera, unique tags, one
changed tag at a time, and one seed per new stress cell. It has no hardware,
real-image, sim-to-real, inter-session, or long-duration evidence.

## Novelty audit

The broad ideas “dynamic landmark SLAM,” “multiple landmark positions,”
“probabilistic map persistence,” and “AprilTags as dynamic entities” are not
novel by themselves:

- Nielsen and Hendeby represent non-static landmarks using multiple discrete
  positions in a factor graph and select hypotheses with MCTS, including real
  data ([IJRR 2024](https://doi.org/10.1177/02783649231215095)). This is a close
  precedent for landmark pose epochs.
- DYNEMO-SLAM jointly estimates robot and dynamic-entity poses and explicitly
  uses AprilTags in simulation and real experiments
  ([arXiv 2025](https://arxiv.org/abs/2503.02050)). This substantially narrows
  any AprilTag/dynamic-entity novelty claim.
- ProbPer-LiLo uses discrete probabilistic object-state classification in a
  factor-graph map-maintenance system and evaluates on real multi-campus data
  ([RA-L 2026](https://doi.org/10.1109/LRA.2026.3653311)).
- Bateman, Harlow, and Heckman perform probabilistic clique-level change
  detection in sparse 3D landmark maps
  ([IROS 2020](https://arxiv.org/abs/2008.00372)).

The potentially publishable contribution is narrower:

> Causal attribution among moved, missing/occluded, sensor-degraded, and
> robot-pose faults, followed by an atomic, rollback-capable local factor-graph
> repair whose new landmark epoch is accepted using independent held-out views
> and bounded against a global oracle.

That combination appears differentiated, but novelty is not yet established.
The repository literature matrix previously missed the closest 2024--2026 work;
this audit adds it, and the stress results still do not demonstrate the proposed
five-way attribution.
The paper must compare directly against the IJRR multi-hypothesis formulation,
probabilistic persistence/change detection, DYNEMO-SLAM where applicable, and
robust factor baselines rather than claiming novelty from pose epochs alone.

## Publication readiness

Current verdict: **not ready for journal submission**.

Blocking evidence gaps:

1. Fix class-appropriate support semantics. Missing/occluded support should use
   repeated expected-visibility misses; robot-fault support should use
   multi-landmark shared inconsistency; moved support can retain geometric
   viewpoints.
2. Make open-room observability a documented applicability condition or supply
   an independently designed coverage policy. Do not tune against the held-out
   stress seeds.
3. Achieve correct diagnosis on occluded, degraded, and robot-fault conditions,
   while retaining zero repair commits for all non-movement faults.
4. Add a commit gate requiring absolute accuracy not to worsen. The noisy
   rotation repair stayed below `0.10 m` but changed error from
   `0.038407644296430225` to `0.04406749802353393 m`.
5. Run the frozen preregistered multi-seed study and report paired bootstrap
   intervals, false alarms per simulated hour, latency by revisit, and
   per-world/per-class results. One seed per cell is exploratory evidence only.
6. Execute the stated baselines and ablations: residual threshold, temporal
   only, perception only, graph only, Huber, DCS, switchable constraints,
   discard/remap, overwrite, global epoch optimization, and local-selection
   variants.
7. Add real-robot or at least recorded real-camera experiments with calibrated
   exposure/illumination, blur, partial occlusion, tag movement, and odometry
   faults. A journal claim about practical robustness needs evidence beyond
   Gazebo.
8. Freeze a clean revision, archive immutable manifests/bags, and reproduce the
   claim audit from a clean checkout.

## Journal strategy

Best realistic target after the blockers are resolved:

1. **Robotics and Autonomous Systems** — the best fit for a full algorithmic
   and experimental paper; its official scope includes theoretical,
   computational, and experimental autonomous-system modules
   ([journal scope](https://www.sciencedirect.com/journal/robotics-and-autonomous-systems)).
2. **IEEE Robotics and Automation Letters (RA-L)** — a strong target if the
   contribution is compressed to causal diagnosis plus safe transactional
   repair and backed by multi-seed and hard  ware results. RA-L seeks concise,
   innovative robotics ideas and application results
   ([official scope](https://www.ieee-ras.org/publications/ieee-robotics-and-automation-letters/)).
3. **Autonomous Robots** — plausible for a broader long-term autonomy story
   with repeated real deployments and downstream navigation benefit; the
   present single-session simulation study is too narrow.
4. **Journal of Field Robotics** — appropriate only after convincing operation
   in a genuinely unstructured or dynamic field setting; its stated focus is
   impactful real-world robotics in such environments
   ([official scope](https://onlinelibrary.wiley.com/journal/15564967)).

IEEE T-RO and IJRR are not realistic targets for the current evidence. T-RO
expects major state-of-the-art advances
([official description](https://www.ieee-ras.org/publications/t-ro/)), while
IJRR expects original, solid work of archival value that others can build upon
([official guidance](https://journals.sagepub.com/author-instructions/ijr)). A
submission to either would need a more general formulation, strong theoretical
analysis, comprehensive modern baselines, a public benchmark, and extensive
real-world validation.

## Recommended paper framing

Avoid “perfect AprilTag classification” and “general dynamic SLAM.” A defensible
working title is:

> **Transactional Local Repair of Changed Fiducial Landmarks with
> Cause-Aware Factor-Graph Diagnostics**

The paper should lead with the safety problem: robust kernels can suppress bad
factors but do not decide whether the tag moved, the camera/robot estimate is
wrong, or visibility was lost, and they do not provide a validated atomic map
mutation. The empirical claim must remain conditional on observability and must
report the failed stress cells alongside successful repairs.
