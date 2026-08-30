# Internal manuscript code-freeze checklist

Target: Monday, 2026-08-17. This is an internal, simulation-only code freeze;
it is not evidence that the manuscript hypotheses are supported.

## Candidate method revision

- [ ] Worktree contains no source or configuration changes after the candidate
  revision is recorded below.
- [ ] Candidate revision: `TO_BE_RECORDED`
- [ ] ROS 2 Lyrical and Gazebo environment description is preserved.
- [ ] Complete non-Gazebo test result is preserved.
- [ ] Four-seed Gazebo smoke matrix and repair launch test pass.
- [ ] Every Gazebo result is appended to `notes/gazebo-failure-log.md`.

## Development qualification

- [ ] Q1 uses a fresh absolute output root and `--qualification-round 1`.
- [ ] Q1 contains 78 calibration, 52 detection, and 78 repair trials.
- [ ] If Q1 fails, at most one development-only correction is made.
- [ ] Any remediation uses a fresh root and `--qualification-round 2`.
- [ ] `qualification_report.json` records
  `ready_to_begin_manuscript: true` before held-out recording begins.
- [ ] Validation and test splits remain untouched during calibration and
  qualification.

## Formal study handoff

- [ ] Frozen diagnosis manifest contains exactly 700 trials.
- [ ] Frozen repair manifest contains exactly 1120 trials.
- [ ] Manifest, model, revision, and qualification-report hashes are recorded
  in the freeze record.
- [ ] All formal commands pass `--dry-run` from a clean checkout.
- [ ] Qualification output and its hash inventory are stored outside transient
  build directories.
- [ ] The generated IEEE conference manuscript remains bound to the frozen
  `claim_audit.json`; missing evidence remains `N/A`.

## Freeze record

Complete this block only after verification:

```text
candidate_revision=
evidence_revision=
qualification_round=
qualification_root=
qualification_report_sha256=
calibrated_model_sha256=
diagnosis_manifest_sha256=
repair_manifest_sha256=
test_summary=
known_failed_or_unsupported_gates=
```

If Q2 fails, preserve and report the failed gates. Do not inspect held-out data,
reduce repetitions, relax gates, or describe the code as evidence-ready.
