#!/usr/bin/env python3
"""Render interval bird's-eye truth-versus-estimate maps for evaluated runs."""

import argparse
import html
import json
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "localization-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def xy(pose):
    return (pose or {}).get("position", [math.nan, math.nan])[:2]


def latest_by_landmark(rows, timestamp):
    result = {}
    for row in rows:
        if row.get("timestamp", math.inf) <= timestamp and row.get("landmark_id") is not None:
            result[row["landmark_id"]] = row
    return result


def render_run(run_dir, output, intervals=5):
    trajectory = jsonl(run_dir / "features/trajectory.jsonl")
    landmarks = jsonl(run_dir / "features/decision_windows.jsonl")
    if not trajectory:
        return None
    indices = sorted({round(i * (len(trajectory) - 1) / (intervals - 1))
                      for i in range(intervals)}) if intervals > 1 else [len(trajectory) - 1]
    figure, axes = plt.subplots(1, len(indices), figsize=(4 * len(indices), 4),
                                sharex=True, sharey=True, constrained_layout=True)
    if len(indices) == 1:
        axes = [axes]
    for axis, index in zip(axes, indices):
        row = trajectory[index]
        timestamp = row["timestamp"]
        history = trajectory[:index + 1]
        truth_path = [xy(item.get("truth_pose")) for item in history]
        estimate_path = [xy(item.get("estimated_pose")) for item in history]
        axis.plot([p[0] for p in truth_path], [p[1] for p in truth_path], color="#111111",
                  linewidth=1.5, label="robot truth")
        axis.plot([p[0] for p in estimate_path], [p[1] for p in estimate_path], color="#1f77b4",
                  linewidth=1.5, label="robot estimate")
        axis.scatter(*xy(row.get("truth_pose")), marker="o", color="#111111", s=45)
        axis.scatter(*xy(row.get("estimated_pose")), marker="x", color="#1f77b4", s=55)
        for landmark_id, landmark in latest_by_landmark(landmarks, timestamp).items():
            truth = xy(landmark.get("tag_truth"))
            estimate = xy(landmark.get("estimated_landmark_pose"))
            axis.scatter(*truth, marker="s", facecolors="none", edgecolors="#2ca02c", s=55)
            axis.scatter(*estimate, marker="+", color="#d62728", s=60)
            axis.annotate(str(landmark_id), truth, fontsize=7)
        axis.set_title(f"t={timestamp:.1f}s\n{row.get('phase', 'N/A')}")
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=.25)
        axis.set_xlabel("world x [m]")
    axes[0].set_ylabel("world y [m]")
    handles = [plt.Line2D([], [], color="#111111", label="robot truth"),
               plt.Line2D([], [], color="#1f77b4", label="robot estimate"),
               plt.Line2D([], [], marker="s", linestyle="none", markerfacecolor="none",
                          markeredgecolor="#2ca02c", label="landmark truth"),
               plt.Line2D([], [], marker="+", linestyle="none", color="#d62728",
                          label="landmark estimate")]
    figure.legend(handles=handles, loc="upper center", ncol=4)
    figure.suptitle(run_dir.name)
    path = output / f"{run_dir.name}.png"
    figure.savefig(path, dpi=170)
    plt.close(figure)
    return path.name


def generate(root, intervals=5):
    output = root / "birds_eye_report"
    output.mkdir(exist_ok=True)
    cards = []
    for run_dir in sorted((root / "runs").iterdir()):
        if not (run_dir / "features/trajectory.jsonl").exists():
            continue
        image = render_run(run_dir, output, intervals)
        cards.append(f'<article><h2>{html.escape(run_dir.name)}</h2>'
                     f'<img src="{html.escape(image)}" alt="Bird eye interval map"></article>')
    document = """<!doctype html><meta charset="utf-8"><title>Bird's-eye trajectory report</title>
<style>body{font:15px system-ui;max-width:1800px;margin:2rem auto;padding:0 1rem;color:#17202a}
img{width:100%;border:1px solid #ddd}article{margin:2rem 0}.note{background:#eef5ff;padding:1rem}</style>
<h1>Ground truth versus estimated map</h1>
<p class="note">Each panel is a synchronized interval snapshot. Lines show robot trajectory history;
symbols show the robot and latest available landmark truth/estimate at that time. Missing landmarks
remain absent rather than being converted to zero.</p>""" + "".join(cards)
    (output / "index.html").write_text(document)
    return output / "index.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--intervals", type=int, default=5)
    args = parser.parse_args()
    print(generate(args.root.resolve(), args.intervals))
