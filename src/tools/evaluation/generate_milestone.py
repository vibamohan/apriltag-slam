#!/usr/bin/env python3
"""Generate the preliminary mentor dashboard and IEEE manuscript starter."""

import argparse
import csv
import html
import json
from pathlib import Path


def shown(value):
    if value is None or value == "":
        return "N/A"
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def latex(value):
    return str(value).replace("_", r"\_").replace("%", r"\%")


def load_rows(root):
    path = root / "tables" / "scenario_results.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in list(row.items()):
            if value == "":
                row[key] = None
            elif key not in ("scenario", "world", "scientific_result"):
                try:
                    row[key] = float(value)
                except (TypeError, ValueError):
                    pass
    return rows


def write_dashboard(root, aggregate, rows):
    output = root / "milestone"
    output.mkdir(exist_ok=True)
    table = []
    for row in rows:
        table.append("<tr>" + "".join(
            f"<td>{html.escape(shown(row.get(key)))}</td>" for key in
            ("scenario", "world", "seed", "scientific_result", "ate_rmse_m",
             "rpe_translation_rmse_m", "landmark_rmse_m",
             "detection_latency_seconds", "repair_success")) + "</tr>")
    document = """<!doctype html><meta charset="utf-8">
<title>Preliminary landmark-repair case studies</title>
<style>body{font:15px system-ui;max-width:1250px;margin:2rem auto;padding:0 1rem;color:#17202a}
.note{background:#fff3cd;padding:1rem;border-radius:.4rem}table{border-collapse:collapse;width:100%}
th,td{padding:.45rem;border-bottom:1px solid #ddd;text-align:left}img{max-width:100%;height:auto}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:1rem}@media(max-width:800px){.grid{grid-template-columns:1fr}}</style>
<h1>Graph-aware diagnosis and repair: mentor milestone</h1>
<p class="note"><strong>Evidence level:</strong> preliminary single-seed case studies. These heterogeneous
examples demonstrate pipeline behavior; they are not a statistical validation study. Missing measurements
remain N/A.</p>
<p>Runs: __SUCCESS__/__TOTAL__ completed; __FAILED__ process failures. Scientific outcomes are evaluated
against each case's declared diagnosis, repair, accuracy, and safety expectations.</p>
<div class="grid"><img src="../plots/scenario_accuracy_comparison.png" alt="Scenario accuracy comparison">
<img src="../plots/diagnosis_confusion_matrix.png" alt="Diagnosis confusion matrix"></div>
<h2>Case audit</h2><table><thead><tr><th>Scenario</th><th>World</th><th>Seed</th><th>Outcome</th>
<th>ATE RMSE [m]</th><th>RPE RMSE [m]</th><th>Landmark RMSE [m]</th>
<th>Detection latency [s]</th><th>Repair success</th></tr></thead><tbody>__ROWS__</tbody></table>
<h2>Additional publication figures</h2><ul>
<li><a href="../plots/localization_before_vs_after_repair.pdf">Repair error before versus after</a></li>
<li><a href="../plots/runtime_vs_graph_fraction.pdf">Runtime versus localized graph fraction</a></li>
<li><a href="../plots/health_method_comparison.pdf">Diagnosis evidence ablations</a></li></ul>
"""
    document = (document.replace("__SUCCESS__", str(aggregate["successful_count"]))
                .replace("__TOTAL__", str(aggregate["run_count"]))
                .replace("__FAILED__", str(aggregate["failed_count"]))
                .replace("__ROWS__", "".join(table)))
    (output / "index.html").write_text(document)


def results_table(rows):
    lines = [r"\begin{table*}[t]", r"\centering", r"\caption{Preliminary single-seed case studies. N/A means the event or measurement did not occur.}",
             r"\begin{tabular}{lllllll}", r"\toprule",
             r"Scenario & World & Result & ATE (m) & RPE (m) & Landmark RMSE (m) & Repair \\", r"\midrule"]
    for row in rows:
        fields = [row.get("scenario"), row.get("world"), row.get("scientific_result"),
                  shown(row.get("ate_rmse_m")), shown(row.get("rpe_translation_rmse_m")),
                  shown(row.get("landmark_rmse_m")), shown(row.get("repair_success"))]
        lines.append(" & ".join(latex(value) for value in fields) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\label{tab:cases}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def manuscript_text():
    return r"""\documentclass[conference]{IEEEtran}
\usepackage{graphicx}
\usepackage{booktabs}
\title{Graph-Aware Diagnosis and Safety-Gated Local Repair of Moved Fiducial Landmarks}
\author{AUTHOR NAMES AND AFFILIATIONS TO BE COMPLETED}
\begin{document}
\maketitle
\begin{abstract}
Fiducial landmarks simplify localization but become harmful constraints when a
mapped marker is displaced. We study a graph-aware model that combines visual,
temporal, visibility, and factor-graph evidence to distinguish landmark movement
from occlusion, absence, image degradation, and robot-pose faults. Confirmed
movement creates a historical landmark pose epoch and triggers a bounded repair
that is committed only after held-out reprojection and rollback checks. This
draft reports preliminary single-seed Gazebo case studies; formal multi-seed
qualification remains future evidence.
\end{abstract}

\section{Introduction}
AprilTag maps provide sparse, identifiable landmarks for localization and SLAM,
but most systems encode a static-world assumption. In a maintained warehouse,
office, or laboratory, a tag may be displaced, covered, removed, or observed
under degraded imaging. Treating every inconsistency as landmark motion risks
corrupting a valid map, while treating a moved tag as a generic outlier discards
the information needed to maintain the map.

The research question is therefore causal and operational: can a robot identify
a persistent moved-then-stationary landmark, distinguish it from sensor and
robot faults, and repair only the statistically coupled graph region without
rewriting valid history? Robust losses can suppress inconsistent constraints,
but suppression alone neither identifies the physical cause nor validates a
replacement landmark pose.

We propose one unified graph-aware repair model. First, a five-state temporal
health model fuses calibrated observation quality, expected visibility, repeated
evidence, and graph-neighborhood consistency. Second, confirmed movement creates
an immutable pose epoch rather than overwriting the prior state. Third, a local
transaction is accepted only when a landmark-motion hypothesis defeats a
camera-correction hypothesis, held-out pixel error improves, covariance is
finite, unaffected-state drift is bounded, and rollback is verified.

The intended contributions are: (1) causal five-state diagnosis for unique
fiducial landmarks; (2) historical pose epochs with reversible, held-out-
validated local graph repair; and (3) an auditable Gazebo protocol that preserves
bags, failures, exact configurations, metrics, and plot data. Claims are limited
to planar, simulation-only, single-event scenarios.

\section{Related Work}
TagSLAM demonstrates factor-graph SLAM and localization with fiducial markers
\cite{pfrommer2019tagslam}, but assumes that mapped tags remain valid. Robust
back-ends such as switchable constraints and Dynamic Covariance Scaling suppress
outlier factors \cite{sunderhauf2012switchable,agarwal2013dcs}; their evaluations
motivate trajectory error, relative pose error, robustness, and runtime metrics.

Dynamic-scene SLAM commonly removes moving image regions or jointly tracks
continuous object motion \cite{bescos2018dynaslam,giberna2025dynemo}. Moving-
landmark graph models instead estimate landmark mobility \cite{xiang2015moving}.
These approaches establish that static-landmark assumptions can distort a
trajectory, but they do not combine multi-cause diagnosis with an atomic,
held-out-validated pose-epoch repair. Multiple-position landmark inference
further means that pose epochs alone are not novel \cite{nielsen2024mcts}.

Our narrower contribution is the intersection of calibrated observation
uncertainty, temporal and neighborhood attribution, persistent map history, and
reversible bounded repair. The relevant outcomes therefore include ATE and RPE,
landmark pose error, per-class diagnosis quality, event latency, held-out repair
improvement, false repairs, optimized graph fraction, and solver runtime.

\section{Preliminary Case Studies}
Eleven predeclared forty-second Gazebo cases use distinct seeds: nine failure or
stress cases and two healthy controls. They span static, corridor, cluttered,
open-room, and noisy-camera worlds. The cases exercise translation, rotation,
occlusion, degradation, removal, robot-pose error, correct repair, and safe
non-repair. Because there is one seed per condition and conditions are
heterogeneous, no confidence interval or population claim is reported.

\input{generated/scenario_results.tex}
\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{../plots/scenario_accuracy_comparison.pdf}
\caption{ATE, translational RPE, and landmark RMSE for each available case.}
\end{figure}

\section{Next Validation Step}
The frozen multi-seed qualification protocol remains the authority for manuscript
claims. It must be resumed without tuning on these demonstrations, and failures
or unsupported measurements must remain part of the record.

\bibliographystyle{IEEEtran}
\bibliography{references}
\end{document}
"""


REFERENCES = r"""@article{pfrommer2019tagslam, author={B. Pfrommer and K. Daniilidis}, title={TagSLAM: Robust SLAM with Fiducial Markers}, journal={arXiv:1910.00679}, year={2019}}
@inproceedings{sunderhauf2012switchable, author={N. S\"underhauf and P. Protzel}, title={Switchable Constraints for Robust Pose Graph SLAM}, booktitle={IROS}, year={2012}}
@inproceedings{agarwal2013dcs, author={P. Agarwal and others}, title={Robust Map Optimization using Dynamic Covariance Scaling}, booktitle={ICRA}, year={2013}}
@inproceedings{xiang2015moving, author={Z. Xiang and others}, title={Robust Graph SLAM in Dynamic Environments}, booktitle={IROS}, year={2015}}
@article{bescos2018dynaslam, author={B. Bescos and others}, title={DynaSLAM}, journal={IEEE Robotics and Automation Letters}, year={2018}}
@article{nielsen2024mcts, author={K. Nielsen and G. Hendeby}, title={Hypothesis Selection with Monte Carlo Tree Search for Feature-Based SLAM in Non-Static Environments}, journal={IJRR}, year={2024}}
@article{giberna2025dynemo, author={M. Giberna and others}, title={DYNEMO-SLAM}, journal={arXiv:2503.02050}, year={2025}}
"""


def generate(root):
    aggregate = json.loads((root / "metrics" / "aggregate_metrics.json").read_text())
    rows = load_rows(root)
    write_dashboard(root, aggregate, rows)
    manuscript = root / "manuscript"
    generated = manuscript / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    (generated / "scenario_results.tex").write_text(results_table(rows))
    (manuscript / "main.tex").write_text(manuscript_text())
    (manuscript / "references.bib").write_text(REFERENCES)
    (manuscript / "Makefile").write_text(
        "all:\n\tlatexmk -pdf -interaction=nonstopmode -halt-on-error main.tex\n"
        "clean:\n\tlatexmk -C main.tex\n")
    return root / "milestone" / "index.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    args = parser.parse_args()
    print(generate(args.result_root.resolve()))


if __name__ == "__main__":
    main()
