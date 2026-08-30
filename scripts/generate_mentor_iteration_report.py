#!/usr/bin/env python3
"""Generate the baseline/iteration audit for the mentor-demo campaign."""

import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "mentor_demo_11world_retry" / "performance_report"

RUNS = (
    ("Open baseline", "mentor_demo_11world_retry", "stress_open_room_translated_20cm"),
    ("Post-event turn", "mentor_demo_open_room_viewpoint_fix", None),
    ("Continuous view", "mentor_demo_open_room_continuous_visibility_fix", None),
    ("Continuous+DCS", "mentor_demo_open_room_dcs_visibility_fix", None),
)


def metrics(root_name):
    return json.loads((RESULTS / root_name / "metrics" / "aggregate_metrics.json").read_text())


def case(root_name, experiment_id=None):
    value = metrics(root_name)
    rows = value["case_results"]
    row = (next(item for item in rows if item["experiment_id"] == experiment_id)
           if experiment_id else rows[0])
    return {
        "label": root_name,
        "ate_m": row["ate_rmse"],
        "detection_rate": row["detection_rate"],
        "repair_success": row["repair_success"],
        "false_degradation_rate": value["landmark_health"]["false_degradation_rate"],
        "scientific_result": row["scientific_result"],
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    open_rows = []
    for label, root, experiment_id in RUNS:
        row = case(root, experiment_id)
        row["iteration"] = label
        open_rows.append(row)

    baseline_static = case("mentor_demo_11world_retry", "static_displaced_landmark_repair")
    improved_static = case("mentor_demo_static_confirmation4_fix")
    focused = json.loads(next((RESULTS / "mentor_demo_static_confirmation4_fix" / "runs").glob(
        "*/metrics/aggregate_metrics.json")).read_text())
    recovery = focused["robot"]["matched_recovery"]
    static_rows = [
        {**baseline_static, "iteration": "Baseline", "recovery_samples": 4,
         "before_rmse": None, "after_rmse": None},
        {**improved_static, "iteration": "4-sample confirmation",
         "recovery_samples": recovery["sample_count"],
         "before_rmse": recovery["before"]["rmse"],
         "after_rmse": recovery["after"]["rmse"]},
    ]

    fields = ("iteration", "scientific_result", "ate_m", "detection_rate",
              "repair_success", "false_degradation_rate")
    with (OUTPUT / "open_room_iteration_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in open_rows)
    with (OUTPUT / "static_repair_comparison.csv").open("w", newline="") as stream:
        static_fields = (*fields, "recovery_samples", "before_rmse", "after_rmse")
        writer = csv.DictWriter(stream, fieldnames=static_fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in static_fields} for row in static_rows)

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    labels = [row["iteration"] for row in static_rows]
    positions = range(len(labels))
    width = .34
    axes[0].bar([x - width / 2 for x in positions],
                [row["repair_success"] or 0 for row in static_rows], width,
                label="repair success")
    axes[0].bar([x + width / 2 for x in positions],
                [row["recovery_samples"] for row in static_rows], width,
                label="matched recovery samples")
    axes[0].axhline(5, color="#555", linestyle="--", linewidth=1,
                    label="minimum samples")
    axes[0].set_xticks(list(positions), labels, rotation=12, ha="right")
    axes[0].set_title("Verified static-repair improvement")
    axes[0].legend(fontsize=8)

    labels = [row["iteration"] for row in open_rows]
    positions = range(len(labels))
    axes[1].bar(positions, [row["ate_m"] for row in open_rows], color="#4472c4")
    for x, row in zip(positions, open_rows):
        axes[1].text(x, row["ate_m"] + .008,
                     f"det={row['detection_rate']:.0f}\nfalse={row['false_degradation_rate']:.3f}",
                     ha="center", va="bottom", fontsize=7)
    axes[1].set_xticks(list(positions), labels, rotation=18, ha="right")
    axes[1].set_ylabel("ATE RMSE [m]")
    axes[1].set_ylim(0, .52)
    axes[1].set_title("Rejected open-room iterations")
    figure.tight_layout()
    figure.savefig(OUTPUT / "iteration_audit.png", dpi=220)
    figure.savefig(OUTPUT / "iteration_audit.pdf")
    plt.close(figure)

    rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(row.get(key)))}</td>" for key in fields) +
        "</tr>" for row in open_rows)
    document = f"""<!doctype html><meta charset=\"utf-8\"><title>Mentor demo performance audit</title>
<style>body{{font:15px system-ui;max-width:1100px;margin:2rem auto;color:#17202a}}
img{{max-width:100%}}table{{border-collapse:collapse;width:100%}}td,th{{padding:.5rem;border-bottom:1px solid #ddd}}
.note{{background:#fff3cd;padding:1rem}}</style>
<h1>Mentor demo: baseline and performance-iteration audit</h1>
<p class=\"note\">Preliminary single-seed evidence. Rejected iterations remain visible; N/A is not zero.</p>
<img src=\"iteration_audit.png\" alt=\"Static repair improvement and rejected open-room iterations\">
<h2>Verified change</h2><p>Four-sample proposal confirmation changed the identical static case from PARTIAL
to PASS: repair success 0 to 1 and recovery support 4 to {recovery['sample_count']}, with false repairs unchanged at 0.</p>
<h2>Rejected open-room experiments</h2><table><tr>{''.join(f'<th>{key}</th>' for key in fields)}</tr>{rows}</table>
<p>Authoritative bags, feature JSONL, metrics, manifests, and logs remain in each linked result directory.</p>"""
    (OUTPUT / "index.html").write_text(document)
    print(OUTPUT / "index.html")


if __name__ == "__main__":
    main()
