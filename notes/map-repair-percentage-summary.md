# Map-repair percentage summary

Percentage improvement is reported as error reduction:

```text
100 × (error_before - error_after) / error_before
```

Positive values indicate improvement; negative values indicate worsening.

| Scenario | Robot localization error | Held-out reprojection error | Landmark error |
|---|---:|---:|---:|
| Static repair | 71.8% improvement | 89.1% improvement | 1.5% improvement |
| Open-room repair | 19.3% improvement | 46.7% improvement | 3.7% worsening |
| Two-example arithmetic mean | 45.6% improvement | 67.9% improvement | 1.1% worsening |

## Paper-ready interpretation

Across these two illustrative repair examples, map repair reduced robot
localization error by an arithmetic mean of 45.6% and held-out reprojection
error by 67.9%. Landmark error was effectively mixed: it improved by 1.5% in
the static case and worsened by 3.7% in the open-room case, for a 1.1% mean
worsening across the two examples.

These values are descriptive single-seed case-study results, not population
estimates. They should be labelled as qualitative or illustrative results in a
paper until repeated multi-seed trials provide uncertainty estimates and
paired statistical comparisons.

## Source artifacts

- `results/fix_static_partial_20260815/error_visualizer/metrics.csv`
- `results/fix_open_room_strong_gate_20260815/error_visualizer/metrics.csv`
