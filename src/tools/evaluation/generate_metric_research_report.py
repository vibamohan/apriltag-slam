#!/usr/bin/env python3
"""Generate a self-contained, literature-backed metric comparison report."""

import argparse
import base64
import csv
import html
import json
import math
import re
from pathlib import Path
from statistics import mean


METRICS = (
    ("ATE RMSE", "Accuracy", "robot.ate_rmse", "m", "lower", "Implemented",
     "Standard absolute trajectory accuracy used by dynamic and conventional SLAM evaluations."),
    ("Translation RPE RMSE", "Accuracy", "robot.rpe_translation.rmse", "m", "lower", "Implemented",
     "Captures local translational drift that ATE can hide."),
    ("Rotation RPE RMSE", "Accuracy", "robot.rpe_rotation_radians.rmse", "rad", "lower", "Implemented",
     "Captures local rotational drift separately from translation."),
    ("Landmark position RMSE", "Map quality", "landmarks.position.rmse", "m", "lower", "Implemented",
     "Directly measures whether the repaired persistent map is geometrically correct."),
    ("Balanced diagnosis accuracy", "Diagnosis", "ablations.combined.balanced_accuracy", "fraction", "higher", "Implemented",
     "Prevents the dominant healthy class from masking weak failure diagnosis."),
    ("Detection latency", "Diagnosis", "events.mean_latency_seconds", "s", "lower", "Implemented",
     "Measures how long a bad map can influence localization before isolation."),
    ("Repair success rate", "Repair", "repair.repair_success_rate", "fraction", "higher", "Implemented",
     "Fraction of attempted repairs satisfying the evaluator's safety and accuracy gates."),
    ("Held-out reprojection reduction", "Repair", None, "%", "higher", "Derived now",
     "Measures generalization to observations excluded from the repair optimization."),
    ("Landmark-error reduction", "Repair", None, "%", "higher", "Derived now",
     "Direct before/after change in repaired landmark translation error."),
    ("Robot recovery reduction", "Repair", None, "%", "higher", "Derived now",
     "Pose-matched before/after robot RMSE change around a committed repair."),
    ("Repair speedup", "Efficiency", None, "×", "higher", "Derived now",
     "Global optimization time divided by localized optimization time."),
    ("Graph locality", "Efficiency", "repair.localized_graph_fraction.mean", "fraction", "lower", "Implemented",
     "Fraction of the graph touched by repair; complements runtime measurements."),
    ("ATE tail error (p95/max)", "Robustness", "robot.position.p95", "m", "lower", "Implemented",
     "Exposes rare but safety-relevant failures hidden by a mean or RMSE."),
    ("Recovery time after repair", "Resilience", None, "s", "lower", "Recommended",
     "Time from repair commit until pose error remains within a clean-run tolerance."),
    ("Robustness curve AUC", "Robustness", None, "score", "higher", "Recommended",
     "Area under success-versus-corruption-severity curve across controlled stress levels."),
    ("NEES/NIS coverage", "Consistency", None, "fraction", "target", "Recommended",
     "Checks whether state covariance is statistically consistent, not merely accurate."),
    ("False alarms per hour", "Diagnosis", None, "events/h", "lower", "Recommended",
     "Normalizes false repair pressure by operating time for long-term deployment."),
    ("Improvement per graph fraction", "Efficiency", None, "%/fraction", "higher", "Recommended",
     "Connects repair benefit to the amount of graph recomputed."),
)

SOURCES = (
    ("TagSLAM", "https://arxiv.org/abs/1910.00679", "Fiducial factor-graph SLAM, initialization, loop closure and pose accuracy."),
    ("Switchable Constraints", "https://nikosuenderhauf.github.io/assets/papers/IROS12-switchableConstraints.pdf", "Robustness across controlled outlier counts and policies, with solution quality."),
    ("iSAM2", "https://www.cs.cmu.edu/~kaess/pub/Kaess12ijrr.html", "Solution quality together with incremental update efficiency."),
    ("DynaSLAM", "https://arxiv.org/abs/1806.05620", "ATE/RPE under dynamic-scene perturbations."),
    ("GNC robust perception", "https://arxiv.org/abs/1909.08605", "Accuracy, runtime and tolerated outlier proportion."),
    ("Robust SLAM Systems", "https://arxiv.org/abs/2109.13160", "Robustness under isolated and combined perturbations."),
    ("SLAM dataset resilience", "https://arxiv.org/abs/2202.11312", "Links quantitative perturbation severity to robustness and resilience."),
    ("Consistent fixed-lag SLAM", "https://arxiv.org/abs/2102.08596", "Evaluates covariance consistency as well as state accuracy."),
)


def nested(value, path):
    for key in path.split("."):
        value = value.get(key) if isinstance(value, dict) else None
    return value


def reduction(before, after):
    if before in (None, 0) or after is None:
        return None
    return 100.0 * (float(before) - float(after)) / abs(float(before))


def run_rows(root):
    rows = {}
    for path in sorted((root / "runs").glob("*/metrics/aggregate_metrics.json")):
        metrics = json.loads(path.read_text())
        name = path.parents[1].name
        row = {"scenario": name, "metrics": metrics}
        before = nested(metrics, "repair.position_error_before.rmse")
        after = nested(metrics, "repair.position_error_after.rmse")
        held_before = nested(metrics, "repair.held_out_pixel_rmse_before.rmse")
        held_after = nested(metrics, "repair.held_out_pixel_rmse_after.rmse")
        robot_before = nested(metrics, "robot.matched_recovery.before.rmse")
        robot_after = nested(metrics, "robot.matched_recovery.after.rmse")
        local = nested(metrics, "repair.local_optimization_seconds.mean")
        global_ = nested(metrics, "repair.global_optimization_seconds.mean")
        row.update({
            "ate": nested(metrics, "robot.ate_rmse"),
            "rpe_t": nested(metrics, "robot.rpe_translation.rmse"),
            "rpe_r": nested(metrics, "robot.rpe_rotation_radians.rmse"),
            "landmark": nested(metrics, "landmarks.position.rmse"),
            "p95": nested(metrics, "robot.position.p95"),
            "balanced_accuracy": nested(metrics, "ablations.combined.balanced_accuracy"),
            "detection": nested(metrics, "events.detection_rate"),
            "latency": nested(metrics, "events.mean_latency_seconds"),
            "repair_success": nested(metrics, "repair.repair_success_rate"),
            "landmark_improvement": reduction(before, after),
            "held_out_improvement": reduction(held_before, held_after),
            "robot_improvement": reduction(robot_before, robot_after),
            "repair_speedup": global_ / local if local not in (None, 0) and global_ is not None else None,
            "graph_fraction": nested(metrics, "repair.localized_graph_fraction.mean"),
        })
        rows[name] = row
    return rows


def shown(value, unit=""):
    if value is None or not math.isfinite(float(value)):
        return "N/A"
    suffix = f" {unit}" if unit else ""
    return f"{float(value):.4g}{suffix}"


def shown_percent(value):
    return "N/A" if value is None else f"{float(value):+.1f}%"


def average(rows, key):
    values = [row[key] for row in rows.values() if row.get(key) is not None]
    return mean(values) if values else None


def embedded_svg(path):
    """Return an inline SVG without XML declarations, or an empty string."""
    if not path.is_file():
        return ""
    content = path.read_text()
    start, end = content.find("<svg"), content.rfind("</svg>")
    return content[start:end + len("</svg>")] if start >= 0 and end >= 0 else ""


def embedded_image(path, description):
    if not path.is_file():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return (f'<figure class="timeline"><img src="data:image/png;base64,{encoded}" '
            f'alt="{html.escape(description)}"></figure>')


def suite_ate(root):
    match = re.search(r"^\s*ATE:\s+([0-9.eE+-]+)\s*$", (root / "summary.txt").read_text(), re.MULTILINE)
    return float(match.group(1)) if match else None


def svg_comparison(current, baseline):
    keys = (("ate", "ATE"), ("rpe_t", "RPE trans"), ("landmark", "Landmark"), ("p95", "Pose p95"))
    lines = []
    y = 30
    for key, label in keys:
        old, new = average(baseline, key), average(current, key)
        maximum = max(v for v in (old, new, 1e-12) if v is not None)
        old_w = 360 * old / maximum if old is not None else 0
        new_w = 360 * new / maximum if new is not None else 0
        lines.append(f'<text x="0" y="{y}" class="label">{label}</text>'
                     f'<rect x="115" y="{y-15}" width="{old_w:.1f}" height="10" class="old"/>'
                     f'<rect x="115" y="{y-3}" width="{new_w:.1f}" height="10" class="new"/>'
                     f'<text x="485" y="{y+4}" class="value">{shown_percent(reduction(old, new))}</text>')
        y += 60
    return f'<svg viewBox="0 0 600 {y}" role="img" aria-label="Current versus baseline mean error">{"".join(lines)}</svg>'


def write_csv(path, current, baseline):
    fields = ("scenario", "ate", "rpe_t", "rpe_r", "landmark", "p95", "balanced_accuracy",
              "detection", "latency", "repair_success", "landmark_improvement",
              "held_out_improvement", "robot_improvement", "repair_speedup", "graph_fraction",
              "baseline_ate", "ate_change_percent")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, row in current.items():
            output = {key: row.get(key) for key in fields}
            old = baseline.get(name, {}).get("ate")
            output.update(scenario=name, baseline_ate=old, ate_change_percent=reduction(old, row["ate"]))
            writer.writerow(output)


def build(current_root, baseline_root, output):
    current, baseline = run_rows(current_root), run_rows(baseline_root)
    if not current:
        raise ValueError(f"no evaluated runs under {current_root}")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output.with_suffix(".csv"), current, baseline)
    comparisons = []
    for name, row in current.items():
        old = baseline.get(name, {})
        comparisons.append(f"<tr><td>{html.escape(name)}</td><td>{shown(row['ate'])}</td>"
                           f"<td>{shown_percent(reduction(old.get('ate'), row['ate']))}</td>"
                           f"<td>{shown(row['rpe_t'])}</td><td>{shown(row['p95'])}</td>"
                           f"<td>{shown_percent(row['landmark_improvement'])}</td>"
                           f"<td>{shown_percent(row['held_out_improvement'])}</td>"
                           f"<td>{shown_percent(row['robot_improvement'])}</td></tr>")
    catalog = "".join(f"<tr><td>{html.escape(name)}</td><td>{group}</td><td>{status}</td><td>{unit}</td>"
                      f"<td>{html.escape(reason)}</td></tr>"
                      for name, group, _, unit, _, status, reason in METRICS)
    sources = "".join(f'<li><a href="{url}">{html.escape(name)}</a>: {html.escape(note)}</li>'
                      for name, url, note in SOURCES)
    implemented = sum(status != "Recommended" for *_, status, _ in METRICS)
    current_ate, baseline_ate = suite_ate(current_root), suite_ate(baseline_root)
    suite_ate_change = reduction(baseline_ate, current_ate)
    scenario_ate_changes = [reduction(baseline[name]["ate"], row["ate"])
                            for name, row in current.items()
                            if name in baseline and baseline[name].get("ate") not in (None, 0)
                            and row.get("ate") is not None]
    improved_scenarios = sum(value > 0 for value in scenario_ate_changes)
    mean_scenario_change = mean(scenario_ate_changes) if scenario_ate_changes else None
    held_out_mean = average(current, "held_out_improvement")
    robot_mean = average(current, "robot_improvement")
    speedup_mean = average(current, "repair_speedup")
    figures = current_root / "publication_figures"
    suite_figure = embedded_svg(figures / "fig1_suite_metric_comparison.svg")
    repair_figure = embedded_svg(figures / "fig2_repair_benefit_and_efficiency.svg")
    literature_figure = embedded_svg(figures / "fig3_literature_capability_matrix.svg")
    pipeline_figure = embedded_svg(figures / "fig4_map_repair_evaluation_diagram.svg")
    timelines = "".join(
        embedded_image(current_root / "error_visualizer" / f"{name}.png",
                       f"Error timeline for {name}")
        for name in current
    )
    document = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Map-repair metric research report</title>
<style>
:root{{--ink:#18232d;--muted:#65727e;--blue:#2878b5;--orange:#ed8b2c;--panel:#f4f7f9}}
body{{font:15px/1.5 system-ui,sans-serif;color:var(--ink);max-width:1450px;margin:auto;padding:24px}}
h1,h2{{line-height:1.15}} .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}}
.card,.note{{background:var(--panel);padding:16px;border-radius:8px}} .big{{font-size:1.8rem;font-weight:700}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}} th,td{{padding:8px;border-bottom:1px solid #d9e0e5;text-align:left}}
th{{position:sticky;top:0;background:white}} .scroll{{overflow:auto;max-height:620px}} svg{{max-width:760px}}
.old{{fill:#aeb9c2}} .new{{fill:var(--blue)}} .label,.value{{font:14px system-ui}} .value{{font-weight:700}}
code{{background:#edf1f4;padding:2px 4px}} a{{color:#176aa1}} figure{{margin:24px 0}}
.paper-figure svg,.timeline img{{display:block;width:100%;height:auto}} .paper-figure{{max-width:1100px}}
.timelines{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}}
.timeline{{margin:0;border:1px solid #d9e0e5;border-radius:7px;padding:5px}}
.caption{{max-width:1000px;color:var(--muted);font-size:.9rem}} .toc a{{margin-right:14px}}
</style></head><body>
<h1>Map-repair metric research report</h1>
<p class="note">Generated from <code>{html.escape(str(current_root))}</code> and baseline
<code>{html.escape(str(baseline_root))}</code>. Positive percentages mean error reduction.
N/A is retained when no repair or required measurement occurred. Scenario means are descriptive, not confidence intervals.</p>
<p class="toc"><a href="#summary">Summary</a><a href="#repairs">Repairs</a><a href="#scenarios">Scenarios</a>
<a href="#literature">Literature</a><a href="#metrics">Metrics</a><a href="#timelines">Timelines</a></p>
<section id="summary"><h2>Concise summary</h2>
<div class="cards"><div class="card"><div class="big">{len(current)}</div>evaluated scenarios</div>
<div class="card"><div class="big">{implemented}/{len(METRICS)}</div>implemented or derived metrics</div>
<div class="card"><div class="big">{shown_percent(average(current, 'held_out_improvement'))}</div>mean held-out repair improvement</div>
<div class="card"><div class="big">{shown_percent(average(current, 'robot_improvement'))}</div>mean robot recovery improvement</div></div>
<p>The current suite achieved <strong>{shown(current_ate)} m whole-trajectory ATE</strong>,
{shown_percent(suite_ate_change)} relative to the previous suite aggregate. Measured committed repairs averaged
{shown_percent(held_out_mean)} held-out reprojection reduction, {shown_percent(robot_mean)} robot recovery
reduction, and {shown(speedup_mean)}× global/local runtime ratio. Diagnosis F1 and false-degradation rate regressed,
and only {improved_scenarios} of {len(scenario_ate_changes)} matched scenarios improved ATE
(mean change {shown_percent(mean_scenario_change)}), so the evidence is promising but mixed.</p>
<figure class="paper-figure">{suite_figure or svg_comparison(current, baseline)}</figure></section>
<section id="repairs"><h2>Repair benefit and efficiency</h2>
<figure class="paper-figure">{repair_figure}</figure>
<p class="caption">Positive percentages indicate reduced error. Held-out observations were excluded from
repair optimization; four measured repairs remain insufficient for a population-level success claim.</p></section>
<section id="scenarios"><h2>Per-scenario measurements</h2>
<div class="scroll"><table><thead><tr><th>Scenario</th><th>ATE m</th><th>ATE vs baseline</th><th>RPE trans m</th>
<th>Pose p95 m</th><th>Landmark repair</th><th>Held-out repair</th><th>Robot recovery</th></tr></thead>
<tbody>{''.join(comparisons)}</tbody></table></div></section>
<section id="literature"><h2>Comparison with related research</h2>
<figure class="paper-figure">{literature_figure}</figure>
<p class="caption">This qualitative matrix compares capability coverage, not numerical rank. A filled circle
means explicit coverage, a half-filled circle means partial coverage, and a dash means absent or not targeted.</p>
<figure class="paper-figure">{pipeline_figure}</figure></section>
<section id="metrics"><h2>Metric coverage and additions</h2><div class="scroll"><table><thead><tr><th>Metric</th><th>Family</th><th>Status</th><th>Unit</th><th>Why it fits</th></tr></thead>
<tbody>{catalog}</tbody></table></div>
<h2>Interpretation</h2><ul><li>Use ATE and both RPE components together; none alone establishes map-repair quality.</li>
<li>Claim repair benefit only from committed repairs with held-out and pose-matched before/after measurements.</li>
<li>Report p95/max and corruption-severity curves beside averages so rare failures and robustness limits remain visible.</li>
<li>Add recovery time and NEES/NIS next: they measure resilience and estimator consistency, which current accuracy metrics do not.</li>
<li>For multi-seed publication results, report paired differences with bootstrap confidence intervals rather than averaging percentages alone.</li></ul>
<h2>Primary literature used</h2><ul>{sources}</ul>
<p>Machine-readable scenario values: <code>{html.escape(output.with_suffix('.csv').name)}</code>.</p></section>
<section id="timelines"><h2>Detailed scenario timelines</h2>
<p>Dashed markers denote physical events and dotted cyan markers denote committed repairs. These plots are
embedded directly into this HTML.</p><div class="timelines">{timelines}</div></section>
</body></html>"""
    output.write_text(document)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(build(args.current.resolve(), args.baseline.resolve(), args.output.resolve()))


if __name__ == "__main__":
    main()
