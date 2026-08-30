# Mentor-demo metrics and literature comparison

**Evaluation date:** 2026-08-15–16

**Current artifacts:** `results/cleanup_regression_mentor_demo_20260815`

**Comparison artifacts:** `results/mentor_demo_all_pass_20260815`

## Scope and interpretation

The current and previous mentor-demo suites each contain eleven heterogeneous,
single-seed Gazebo scenarios. All eleven current scenarios completed recording,
feature extraction, and evaluation. These results are preliminary case studies,
not population estimates.

The comparison below must not be interpreted as a causal estimate of map repair
or code cleanup. A causal repair comparison requires paired executions of the
same scenario and seed with repair enabled and disabled while holding every
other condition fixed. Likewise, small simulator and estimator variations can
affect comparisons between two independently executed suites.

## Generated reports

- [Literature-backed metrics dashboard](../results/cleanup_regression_mentor_demo_20260815/metric_research/index.html)
- [Machine-readable metric table](../results/cleanup_regression_mentor_demo_20260815/metric_research/index.csv)
- [Per-scenario error visualizer](../results/cleanup_regression_mentor_demo_20260815/error_visualizer/index.html)
- [Reusable report generator](../src/tools/evaluation/generate_metric_research_report.py)
- [Publication figures and captions](../results/cleanup_regression_mentor_demo_20260815/publication_figures/captions.md)
- [Reusable publication-figure generator](../src/tools/evaluation/generate_publication_metric_figures.py)
- [Gazebo result log](gazebo-failure-log.md)

The generator compiled successfully, produced exactly eleven scenario rows, and
the visualization tests passed (`2 passed`).

## Whole-trajectory ATE

Whole-trajectory absolute trajectory error (ATE) is calculated as position RMSE
over every valid, time-aligned trajectory sample in the evaluated suite.

| Suite | Whole-trajectory ATE RMSE |
|---|---:|
| Previous mentor-demo suite | 0.08378 m |
| Current mentor-demo suite | 0.06044 m |
| Relative error reduction | 27.9% |

The 27.9% value is the reduction in the suite-level, sample-weighted RMSE. It is
not the arithmetic mean of per-scenario percentage changes. In matched
scenario-level comparisons, ATE improved in four of eleven scenarios and the
arithmetic mean percentage change was **−8.7%**, meaning an average worsening.
This apparent disagreement is expected when scenarios contain different sample
counts and error magnitudes: the suite-level RMSE gives more influence to runs
with more samples and larger squared errors.

The current whole-trajectory ATE is a complete-run accuracy measurement. The
reported 58.6% robot recovery improvement is a different metric based on
pose-matched windows around repair commits. It must not be presented as a
58.6% whole-trajectory ATE improvement.

## Aggregate suite comparison

| Metric | Previous | Current | Change and direction |
|---|---:|---:|---|
| Whole-trajectory ATE RMSE | 0.08378 m | 0.06044 m | 27.9% lower |
| Translation RPE RMSE | 0.02755 m | 0.02644 m | 4.0% lower |
| Rotation RPE RMSE | 0.01239 rad | 0.01124 rad | 9.3% lower |
| Landmark position RMSE | 0.1141 m | 0.07907 m | 30.7% lower |
| Landmark position p95 | 0.1564 m | 0.1249 m | 20.1% lower |
| Repair success rate | 0.80 | 1.00 | increased |
| Median repair latency | 10.83 s | 10.17 s | 6.1% lower |
| Failure detection rate | 1.00 | 1.00 | unchanged |
| Mean detection latency | 6.156 s | 6.547 s | 6.4% higher/worse |
| Diagnosis F1 | 0.6871 | 0.6311 | lower/worse |
| False-degradation rate | 0.007882 | 0.01143 | higher/worse |

The current suite therefore improved aggregate localization, landmark accuracy,
repair acceptance, and repair latency, but diagnosis quality did not uniformly
improve. The unchanged 100% detection rate does not compensate for the lower F1
and increased false-degradation rate.

## Committed-repair measurements

Four current scenarios produced committed repairs with the measurements needed
for before/after comparison.

| Repair metric | Arithmetic mean across measured repairs |
|---|---:|
| Held-out reprojection-error reduction | 61.2% |
| Pose-matched robot RMSE reduction | 58.6% |
| Repaired-landmark error reduction | 2.4% |
| Global/local optimization runtime ratio | 7.77× |
| Observed false repairs | 0 |

Positive error-reduction percentages use:

```text
100 × (error_before - error_after) / error_before
```

The held-out metric is especially important because its observations were not
used to optimize the proposed repair. It provides evidence that repair benefits
generalize beyond the fitted factors. Nevertheless, four repairs are too few
for a population-level success or false-repair claim.

## Comparison with related research

Cross-paper numerical comparisons are approximate because the studies use
different sensors, maps, trajectories, corruption processes, alignment rules,
hardware, and datasets. The numbers below establish context rather than a
leaderboard.

| Topic or study | Reported emphasis or result | Comparison with this project |
|---|---|---|
| [DYNEMO-SLAM](https://arxiv.org/abs/2503.02050) | Reports a 49.97% ATE reduction relative to its baseline across simulation and real-world experiments, while modeling dynamic entities. | The current suite-level ATE reduction is 27.9%, so it is numerically smaller. The 58.6% robot recovery result is larger but is a local repair-window metric and is not directly comparable to whole-trajectory ATE. DYNEMO-SLAM also has stronger real-world evidence. |
| [Plug-and-Play SLAM](https://arxiv.org/abs/2003.00754) | Reports approximately 0.037–0.110 m ATE across stages for its simulated incremental LiDAR configurations, together with RPE and processing rate. | The current 0.06044 m ATE falls inside that broad range. This supports plausibility but not superiority because the sensing modality, path lengths, and environments differ. |
| [TagSLAM](https://arxiv.org/abs/1910.00679) | Provides AprilTag-based factor-graph SLAM, robust initialization, localization, calibration, and loop-closure demonstrations. | This project adds causal landmark-health states and validated replacement-pose repair. TagSLAM remains the appropriate static-fiducial system baseline, but its paper does not provide an equivalent transactional repair metric. |
| [Robust Graph SLAM with Moving Landmarks](https://cs.brown.edu/people/zr1/publications/iros2015/iros2015.pdf) | Introduces landmark mobility variables and EM-based estimation, evaluated as increasing numbers of landmarks move. | This project offers more explicit failure attribution, discrete pose epochs, held-out repair validation, rollback, and locality measurements. The moving-landmark study provides stronger systematic corruption scaling. |
| [Switchable Constraints](https://nikosuenderhauf.github.io/assets/papers/IROS12-switchableConstraints.pdf) | Tests robust graph optimization under controlled incorrect loop closures and reports tolerance to large outlier counts. | Switchable constraints suppress inconsistent factors but do not identify a physical cause or install a validated landmark replacement. A direct implementation remains necessary for a fair robustness baseline. |
| [Dynamic Covariance Scaling](https://ais.informatik.uni-freiburg.de/publications/papers/agarwal13iros.pdf) | Robustly downweights inconsistent constraints and compares pose-graph accuracy and computation. | DCS is a relevant post-hoc robust-weighting baseline. It does not provide causal diagnosis, pose epochs, held-out repair, or transactional rollback. |
| [Graduated Non-Convexity](https://arxiv.org/abs/1909.08605) | Reports robust estimation under roughly 70–80% outliers, with accuracy and runtime comparisons across spatial-estimation tasks. | The current suite has not measured maximum tolerable corruption or success-versus-outlier curves. It provides richer fault attribution and map correction, but weaker corruption-scale evidence. |
| [DynaSLAM](https://arxiv.org/abs/1806.05620) | Evaluates ATE/RPE after detecting and removing dynamic image content. | DynaSLAM rejects dynamic information, whereas this project attempts to retain a displaced persistent landmark by repairing its state. The held-out repair reduction measures a capability DynaSLAM does not target. |
| [iSAM2](https://www.cs.cmu.edu/~kaess/pub/Kaess12ijrr.html) | Evaluates incremental smoothing in terms of solution quality and computational efficiency using real and simulated datasets. | The measured 7.77× local/global runtime ratio supports the locality motivation, but a direct iSAM2/global-oracle experiment over graph sizes is needed before making a scalability claim. |
| [Robust SLAM Systems: Are We There Yet?](https://arxiv.org/abs/2109.13160) | Evaluates SLAM robustness under isolated and combined perturbations and long-term operating conditions. | The current heterogeneous suite is directionally aligned, but lacks repeated severity sweeps, long-duration trials, and statistical uncertainty. |
| [Consistent fixed-lag SLAM](https://arxiv.org/abs/2102.08596) | Evaluates estimator covariance consistency as well as state accuracy. | The current evaluator reports accuracy but not NEES/NIS coverage, so it cannot yet determine whether covariance remains statistically consistent after repair. |

## Defensible conclusion

The present evidence supports the following statement:

> Across eleven preliminary single-seed Gazebo cases, the current system
> achieved 0.06044 m whole-trajectory ATE and a 27.9% reduction in aggregate ATE
> relative to the previous suite. Four committed repairs produced 61.2% mean
> held-out reprojection-error reduction, 58.6% mean pose-matched robot-error
> reduction, zero observed false repairs, and a 7.77× mean global-to-local
> optimization runtime ratio. Diagnosis F1 and false-degradation rate worsened,
> and matched per-scenario ATE improved in only four of eleven cases; therefore
> these results are promising preliminary evidence, not a state-of-the-art or
> causal superiority claim.

The strongest differentiated result is the combination of held-out repair
benefit, pose recovery, rollback-capable replacement, and bounded optimization.
Most neighboring methods reject, mask, or downweight inconsistent information
rather than validating and committing a replacement landmark state.

## Evidence needed for a paper-level comparison

1. Run paired repair-enabled and repair-disabled trials for identical scenarios,
   seeds, bags, and parameters. Report paired whole-trajectory ATE differences.
2. Repeat each condition over enough independent seeds to report bootstrap 95%
   confidence intervals and the complete distribution, not only means.
3. Add direct DCS, switchable-constraint, GNC, discard/remap, overwrite, and
   global-repair baselines using the same observations and evaluator.
4. Sweep landmark displacement, rotation, missing duration, occlusion severity,
   sensor noise, robot-pose fault, and simultaneous corrupted-landmark count.
5. Report robustness-curve AUC, recovery time, false alarms per simulated hour,
   tail error, graph fraction, runtime, and improvement per graph fraction.
6. Add NEES/NIS coverage where valid covariance and ground truth are available.
7. Reproduce the result on recorded or physical-robot data before claiming
   real-world robustness.
