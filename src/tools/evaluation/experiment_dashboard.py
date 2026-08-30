#!/usr/bin/env python3
"""Create a dependency-free HTML dashboard for experiment progress."""

import argparse
import html
import json
from pathlib import Path


def state(run):
    if (run / "COMPLETED").exists(): return "complete"
    if (run / "FAILED.json").exists(): return "failed"
    return "active"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for root in args.roots:
        for run in sorted((root / "runs").glob("*")) if (root / "runs").exists() else []:
            if not run.is_dir(): continue
            trial = json.loads((run / "trial.json").read_text()) if (run / "trial.json").exists() else {}
            rows.append((root.name, run.name, state(run), trial.get("trial", {}).get("world", "N/A"),
                         trial.get("trial", {}).get("split", "N/A")))
    body = "".join("<tr><td>%s</td><td>%s</td><td class='%s'>%s</td><td>%s</td><td>%s</td></tr>" %
                   tuple(html.escape(str(value)) for value in (root, run, status, status, world, split))
                   for root, run, status, world, split in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("<!doctype html><meta charset='utf-8'><title>Experiment progress</title>"
        "<style>body{font:14px system-ui;margin:2rem}table{border-collapse:collapse}td,th{padding:.4rem;border:1px solid #bbb}"
        ".complete{background:#cfead1}.failed{background:#f5c1c1}.active{background:#fff0b3}</style>"
        f"<h1>Experiment progress</h1><p>{len(rows)} runs</p><table><tr><th>Root</th><th>Run</th><th>Status</th><th>World</th><th>Split</th></tr>{body}</table>")


if __name__ == "__main__":
    main()
