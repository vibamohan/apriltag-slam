# Model research limitations

## Scope of current evidence

The current model results are development evidence from historical simulation
artifacts. They are not protected-test results, qualification results, or evidence
of physical-robot performance. Validation groups were held out by the dataset
builder to provide all five classes; this is not equivalent to a preregistered,
independently collected validation campaign.

## Dataset limitations

- Class support remains strongly imbalanced, and minority examples may repeat
  closely related simulator conditions.
- Historical artifacts span multiple runs and potentially multiple code/configuration
  states. A frozen-revision recollection is required for final claims.
- World and seed diversity is not yet demonstrated independently for every class.
- Labels are derived from simulator/run metadata and may not capture ambiguous or
  gradually developing real-world faults.

## Model limitations

- Validation-only calibration can change decision thresholds but cannot repair a
  representation that does not separate classes.
- The Gaussian Bayesian/HMM emissions make restrictive distributional assumptions;
  current robot-fault and occlusion performance indicates those assumptions are not
  sufficient for this development dataset.
- MLP predictions omit graph context. Static GraphSAGE omits temporal context. Their
  comparison with temporal GraphSAGE should be presented as an architectural
  limitation/ablation, not as an expectation of equal accuracy.
- Hyperparameter searches and calibration reuse the development validation split.
  Report search breadth and avoid treating the selected validation score as an
  unbiased generalization estimate.

## Deployment and claim limitations

- No protected-test evaluation has been performed for these candidates.
- Zero unsafe repair commits must be established by the qualification and frozen
  repair-on/off studies; classifier validation alone cannot establish this gate.
- Results remain simulation-only. Real-time execution was not demonstrated on this
  VM, and no recorded or physical-robot experiment currently supports transfer
  claims.
- Report per-class recall, calibration, support, confidence intervals, and failure
  cases. Overall accuracy alone is misleading under the observed imbalance.

## Required verification before publication

1. Recollect every class across independently chosen worlds and seeds from one clean,
   frozen revision, with preregistered group-level train/validation/test assignments.
2. Freeze models using training and validation only, then run formal qualification.
3. Evaluate the protected test split exactly once after qualification succeeds.
4. Execute paired repair experiments, baselines, robustness sweeps, and multi-seed
   bootstrap confidence intervals from the same frozen revision.
