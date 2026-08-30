# Repository agent instructions

## Gazebo test reporting is mandatory

Whenever an agent runs, resumes, reevaluates, or analyzes a Gazebo simulation
that produces a result summary, it MUST append an entry to
`notes/gazebo-failure-log.md` before completing the task.

This applies whether the simulation passes, partially succeeds, fails, crashes,
times out, produces `N/A`, rejects a repair, or exposes poor metrics. A clean
process exit does not exempt the run from logging.

Each appended entry MUST use the format defined at the top of the log and state:

- timestamp and concise test name;
- `PASS`, `PARTIAL`, or `FAIL`;
- exact artifact/result directory;
- world, scenario/failure, seed, duration, trajectory, and mutation mode;
- the specific measured output summary, using actual numbers only;
- failed-run count and process failure reason, if any;
- repair proposal/status counts and the exact reason for every repair `N/A`;
- the observed failure or limitation;
- a concise evidence-based explanation of what the result means;
- numbered, concrete next steps with a verification test and pass condition.

Rules:

1. The log is append-only. Never delete or silently rewrite an earlier result.
   If an entry is factually wrong, append a dated correction referencing it.
2. Never fabricate, round into a more favorable result, omit a bad run, or turn
   missing data into zero.
3. Use `N/A` only when the event or required measurement did not occur, and
   explicitly explain why.
4. Link or name the preserved artifacts so another researcher can reproduce the
   interpretation from bags, manifests, CSV files, and logs.
5. Distinguish algorithm failure, simulator/trajectory failure, safety-gate
   rejection, evaluator failure, and unsupported evaluation. Do not describe a
   completed process as scientific success without metric evidence.
6. If no Gazebo summary test was run during the task, do not create a synthetic
   log entry.
