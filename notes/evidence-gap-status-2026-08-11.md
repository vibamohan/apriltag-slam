# Blocking-evidence implementation status — 2026-08-11

The repository is not publication-ready. This ledger distinguishes implemented
mechanisms from evidence that has actually passed. All Gazebo numbers below are
single-seed development results and remain exploratory.

## 1. Class-appropriate support semantics — implemented, exploratory only

- Missing and occluded/degraded support now uses repeated expected-visibility
  misses; degraded support can also use repeated low-quality observations.
- Robot-fault support now requires three currently observed and independently
  inconsistent landmark groups plus a large shared optimized-pose correction,
  yielding two distinct supporting neighbors for each group.
- Moved support retains geometrically distinct target viewpoints.
- The evaluator records the support rule and support coverage by class.

Fresh development results:

- static occlusion: event detection `1.0`, supported class precision/recall
  `1.0/1.0` on `2/4` supported truth rows, raw recall `0.5`, commits `0`;
- static degradation: event detection `1.0`, supported class precision/recall
  `1.0/1.0` on `2/3` supported truth rows, raw recall
  `0.6666666666666666`, commits `0`;
- corridor removal: unhealthy precision/recall `1.0/1.0`, exact missing recall
  `0.5294117647058824` after the intended transient occluded state, commits `0`;
- triggered static robot fault: event detection `1.0`, robot-fault precision
  `0.6811594202898551`, recall `0.8392857142857143`, commits `0`;
- moved qualification after the stricter shared-inconsistency gate: event
  detection `1.0`, latency `0.5079999999999991 s`, moved recall
  `0.8695652173913043`, no robot-fault predictions, but `34` false healthy
  degradations and no repair proposal;
- target-local attribution qualification: event detection `1.0`, zero healthy
  degradations, one commit, absolute target error
  `0.16958819371463077 m` to `0.02661821893046833 m`, and recovery RMSE
  `0.13475758338525032 m` to `0.030021205208295328 m`. Detection took four
  revisits, so the separate frozen revisit-latency gate remains to be tested.

These results do not satisfy perfect frame-level classification or multi-seed
evidence.

## 2. Open-room observability — applicability documented, coverage policy absent

`README.md` and `experiments/README.md` now make the repair claim conditional on
three distinct target viewpoints and two healthy anchors across three poses.
Unsupported open-room coverage must be reported as unsupported, not success.
No independently designed open-room coverage controller has been supplied.

## 3. Non-movement diagnosis and zero repair — partial

Occlusion and degradation passed event-level diagnosis on one development seed
each, and the delayed robot fault passed event-level diagnosis with zero repair
actions. Frame-level transition and recovery errors remain. An earlier
post-EKF development robot-fault run committed one false repair; the subsequent
shared-pose gate eliminated it on one fresh seed. This is not enough to claim a
zero false-repair rate across conditions or seeds.

## 4. Absolute-accuracy non-worsening gate — implemented in qualification

A committed repair now counts as scientific success only if post-error is below
`0.10 m` and no greater than pre-error. The repair qualification controller and
claim audit require an absolute non-worsening rate of `1.0`. This is explicitly
a simulator/recorded-truth gate; deployed runtime cannot use ground truth and
continues to use held-out reprojection and rollback checks. The prior noisy
rotation result (`0.038407644296430225` to `0.04406749802353393 m`) now fails
qualification despite remaining below `0.10 m`.

## 5. Frozen multi-seed study — infrastructure ready, study not executed

The evaluator reports clustered bootstrap intervals, false moved-alarm episodes
per simulated hour, latency by revisit, per-class, per-world, and per-condition
results. The conference protocol now generates `700` diagnosis trials and
`1120` repair trials at the preregistered `10` primary/`5` comparator seed
counts. Events are synchronized to a `20`-observation target warmup; robot
faults require three warmed landmarks, and unsupported coverage is explicit.
Formal recording has not begun and the implementation worktree is currently
dirty, so no study revision or manifest is frozen yet.

## 6. Baselines and ablations — implemented, formal evidence missing

Executable/post-hoc diagnosis rows exist for residual threshold, temporal only,
perception only, graph only, proposed fusion, Huber, DCS, and switchable
constraints. Discard/remap, overwrite, global epoch optimization, temporal
window, and observation-induced selection are now distinct executable graph
methods with paired manifest cells. The formal claim audit names required
methods and fails if any are absent. One overwrite development trial verified
parameter plumbing but produced no moved proposal, so no comparator transaction
metric exists yet. The proposed repair is now exercised on one development
seed with real held-out, nonworsening, runtime, locality, and recovery metrics.
H2 remains blocked until frozen trials produce real rows for every required
comparator.

## 7. Real evidence — excluded from conference claim

`experiments/real_camera_protocol.md` freezes apparatus metadata, calibration,
condition cells, required bag topics, truth capture, split rules, and pass
conditions for exposure, illumination, blur, occlusion, movement, removal, and
odometry faults. No real-camera or real-robot bags have been supplied, so
practical robustness remains unevaluated. The planned IEEE conference paper is
therefore explicitly simulation-only; real-world robustness is future work,
not a supported claim.

## 8. Clean freeze and audit reproduction — tooling implemented, freeze pending

The publication controller refuses formal diagnosis/repair from a dirty
worktree, hashes manifests and the frozen model, preserves failed attempts, and
supports clean-checkout replay. Validated bags now receive streaming SHA-256
hashes; the archive tool freezes every study file, and the reproduction tool
rebuilds and compares the claim audit from bag-backed staging directories. The
current implementation worktree is dirty and no immutable archive or verified
clean-checkout reproduction exists yet.

## Immediate publication gate

Do not claim supported results yet. A moved-repair qualification has now passed
on one disjoint development seed. The next defensible work is to freeze a clean
revision and immutable manifests, execute the study without held-out tuning,
reproduce the audit, and generate the IEEE conference manuscript.

## 2026-08-11 17:45 PDT addendum — current clean freeze and failed host gate

The statements above that the worktree is dirty and manifests are not frozen
are superseded by this dated addendum. Revision
`daecebecbc0bba212ee6e6677f48f3c4b208d4a1` is clean and passes `72/72`
unit/integration contracts. Its dry-run formal root is
`results/publication_20260811_daecebe/`; diagnosis manifest SHA-256 is
`e3d698bc51966bd2dab44257cff588e37cbf4325d5d04b8bf10cf3f88b2ca09f`
with `700` cells, and repair manifest SHA-256 is
`1e985c38ac5b678ad8d287510fc4a9c1400ea6693f50e549c4e9eace33dbb8ce`
with `1120` cells.

The duration protocol now records `/clock`, measures the requested interval in
simulation time, rejects backward clock motion, retains wall time separately,
and applies a preregistered `10` times plus `120 s` wall-time guard. Detection-
dependent topics remain recorded but are not universal validity requirements;
`/clock`, camera, pose, ground truth, visibility, and health streams remain
mandatory. This closes the earlier ambiguity in which wall-time bag duration
could be mistaken for simulated exposure duration.

Formal execution is still not authorized on this host. The clean preflight and
subsequent development-only renderer checks showed intermittent zero-image
Ogre 2 runs; the installed Ogre 1 backend failed because it requires an X
display. Every attempt is preserved in `notes/gazebo-failure-log.md`. No
held-out formal cell has run under this revision. The next gate is environmental:
the unchanged four-seed Ogre 2 headless smoke matrix must pass `4/4` on a host
with a functioning render device/software EGL stack before calibration,
qualification, the `1820`-cell study, archive reproduction, or manuscript
claims can proceed.
