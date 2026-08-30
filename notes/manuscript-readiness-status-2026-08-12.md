# Manuscript-readiness implementation status — 2026-08-12

The code path needed to begin defensible manuscript experiments is implemented,
but classification and repair performance are not yet qualified. Do not treat
software-test or renderer-smoke success as an algorithm result.

## Completed

- The modified mapping and bringup packages compile.
- `80/80` non-Gazebo unit, integration, schema, and world-contract tests pass.
- The headless four-seed evidence-path matrix passes `4/4` when DDS sockets are
  permitted. The exact result and preceding infrastructure failures are
  preserved in `notes/gazebo-failure-log.md`.
- Calibration, detection qualification, and repair qualification use disjoint
  development seeds generated independently of formal repetition counts.
- Detection qualification contains `52` deployed-method trials; repair
  qualification contains `78` deployed-method trials.
- The calibrated model freezes every runtime health decision control.
- Repair qualification now requires at least `0.80` successful, accurate moved
  repairs rather than accepting any nonzero success rate.
- The repair epoch boundary stops advancing when moved belief begins rising,
  retaining early post-change observations needed for proposal fitting.
- `qualification_report.json` binds exact audits, manifest/model hashes,
  revision, artifact paths, failed gates, and reproduction commands.

## Remaining evidence gate

Run, in order, from the same source revision and output root:

```bash
study=/absolute/path/to/development-qualification
./scripts/run_publication_study.sh "$study" --phase qualification
```

Manuscript experiments may begin only when
`qualification_report.json` records `"ready_to_begin_manuscript": true`.
Validation and test splits remain untouched until that point. Every Gazebo
attempt, including failures and retries, must remain preserved and appended to
the mandatory continual-failure log.

## Current interpretation

Renderer readiness is established on this host under the required permissions.
Good AprilTag classification and map-repair performance are still unmeasured
under the new multi-seed qualification protocol. The repository is therefore
implementation-ready for qualification, not yet evidence-ready for manuscript
claims.
