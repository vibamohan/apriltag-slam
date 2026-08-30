#!/usr/bin/env python3
"""Generate an evidence-bound IEEE conference manuscript from frozen study artifacts."""

import argparse
import json
from pathlib import Path
import shutil


def load(path):
    if not path.exists():
        raise FileNotFoundError(f"required manuscript evidence is missing: {path}")
    return json.loads(path.read_text())


def value(number, digits=3):
    return "N/A" if number is None else f"{float(number):.{digits}f}"


def verdict(flag):
    return "Supported" if flag is True else "Not supported"


def write_results_table(path, diagnosis, repair, trajectory):
    path.write_text(r"""\begin{table}[t]
\caption{Held-out test metrics. N/A denotes unavailable evidence, never zero.}
\label{tab:results}
\centering\small
\begin{tabular}{lr}
\hline
Metric & Result \\
\hline
Moved-landmark average precision & %s \\
False moved alarms (h$^{-1}$) & %s \\
Median detection revisits & %s \\
Held-out pixel RMSE before & %s \\
Held-out pixel RMSE after & %s \\
Localized graph fraction & %s \\
Local/global error ratio & %s \\
Local/global runtime ratio & %s \\
False repair rate & %s \\
Event coverage rate & %s \\
Absolute non-worsening rate & %s \\
Robot ATE RMSE (m) & %s \\
Post-repair recovery improvement & %s \\
\hline
\end{tabular}
\end{table}
""" % tuple(value(item) for item in (
        diagnosis.get("moved_average_precision"),
        diagnosis.get("false_moved_alarms_per_simulated_hour"),
        diagnosis.get("detection_revisits_median"),
        repair.get("held_out_pixel_rmse_before_mean"),
        repair.get("held_out_pixel_rmse_after_mean"),
        repair.get("localized_graph_fraction_mean"),
        repair.get("local_to_global_error_ratio_mean"),
        repair.get("local_to_global_runtime_ratio_mean"),
        repair.get("false_repair_rate"),
        diagnosis.get("event_coverage_rate"),
        repair.get("absolute_accuracy_nonworsening_rate"),
        trajectory.get("ate_rmse"),
        trajectory.get("recovery_improvement"))))


def tex_escape(text):
    return str(text).replace("_", r"\_")


def write_class_table(path, diagnosis):
    events = diagnosis.get("per_class_event_detection", {})
    rows = []
    for name in ("moved", "missing", "occluded_or_degraded", "robot_fault"):
        result = events.get(name, {})
        rows.append("%s & %s / %s & %s \\\\" % (
            tex_escape(name), result.get("detected_count", 0),
            result.get("event_count", 0), value(result.get("detection_rate"))))
    path.write_text("""\\begin{table}[t]
\\caption{Exact-class event-level diagnosis on the held-out test split.}
\\label{tab:classes}
\\centering\\small
\\begin{tabular}{lrr}
\\hline
Class & Detected & Rate \\\\
\\hline
""" + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n\\end{table}\n")


def write_comparator_table(path, repair):
    comparisons = repair.get("paired_repair_comparisons", {})
    rows = []
    for method, result in sorted(comparisons.items()):
        rows.append("%s & %s & %s \\\\" % (
            tex_escape(method).replace("/", " / "), result.get("paired_unit_count", 0),
            value(result.get("moved_repair_success_rate_difference"))))
    if not rows:
        rows.append("N/A & 0 & N/A \\\\")
    path.write_text("""\\begin{table}[t]
\\caption{Paired repair comparisons. Difference is proposed minus comparator.}
\\label{tab:comparators}
\\centering\\scriptsize
\\begin{tabular}{lrr}
\\hline
Comparator & Pairs & Success difference \\\\
\\hline
""" + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n\\end{table}\n")


def write_claim_table(path, audit):
    support = audit.get("claim_support", {})
    path.write_text(r"""\begin{table}[t]
\caption{Pre-registered claim audit.}
\label{tab:claims}
\centering\small
\begin{tabular}{lll}
\hline
Claim & Required evidence & Outcome \\
\hline
H1 & paired AP, alarms, delay & %s \\
H2 & $\geq10\%%$ held-out reduction & %s \\
H3 & error, factors, runtime & %s \\
Safety & zero false commits & %s \\
\hline
\end{tabular}
\end{table}
""" % tuple(verdict(support.get(key)) for key in ("h1", "h2", "h3", "safety")))


def write_figure(path, audit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    support = audit.get("claim_support", {})
    labels = ["H1", "H2", "H3", "Safety"]
    values = [1 if support.get(label.lower()) else 0 for label in labels]
    figure, axis = plt.subplots(figsize=(3.35, 1.8))
    axis.bar(labels, values, color=["#2a9d8f" if item else "#e76f51" for item in values])
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("Gate passed")
    axis.set_yticks([0, 1])
    axis.grid(axis="y", alpha=.25)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def narrative(audit):
    support = audit.get("claim_support", {})
    supported = [name.upper() for name in ("h1", "h2", "h3") if support.get(name)]
    unsupported = [name.upper() for name in ("h1", "h2", "h3") if not support.get(name)]
    first = ("The frozen evaluation supports " + ", ".join(supported) + "." if supported else
             "None of H1--H3 passed every pre-registered gate.")
    second = (" The evidence does not support " + ", ".join(unsupported) + "." if unsupported else "")
    safety = (" The safety gate passed with no false held-out repair commits." if
              support.get("safety") else " The safety gate did not pass.")
    return first + second + safety


PLACEHOLDER = "TO BE COMPLETED BEFORE SUBMISSION"


def manuscript_text(audit, metadata=None, has_model_table=False):
    result_text = narrative(audit)
    metadata = metadata or {}
    author = metadata.get("latex_author", "AUTHOR NAMES AND AFFILIATIONS " + PLACEHOLDER)
    funding = metadata.get("funding", PLACEHOLDER)
    acknowledgments = metadata.get("acknowledgments", PLACEHOLDER)
    template = r"""\documentclass[conference]{IEEEtran}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{amsmath}
\title{Graph-Aware Diagnosis and Safety-Gated Local Repair of Moved Fiducial Landmarks}
\author{__AUTHOR__}
\begin{document}
\maketitle
\begin{abstract}
Persistent fiducial landmarks simplify robot localization but create a brittle
assumption: a tag that is physically moved may be treated as a valid static map
constraint. We present a simulation-only system that fuses perception quality,
temporal health inference, and factor-graph consistency to distinguish moved
landmarks from camera degradation, occlusion, absence, and robot-pose faults.
Confirmed changes create immutable landmark pose epochs and a connected local
optimization is committed only after camera-versus-landmark hypothesis testing,
independent held-out reprojection validation, and rollback checks. A frozen,
multi-world Gazebo study compares least squares, robust graph models, and
diagnostic ablations. All conclusions are generated from immutable bags and
clustered trial-level confidence intervals.
\end{abstract}
\begin{IEEEkeywords}
SLAM, localization, fault diagnosis, fiducial markers, resilient robotics
\end{IEEEkeywords}

\section{Introduction}
Fiducial maps are often assumed static even when deployed in environments where
markers can be displaced, hidden, removed, or observed under degraded imaging.
A moved marker can then inject a coherent but incorrect constraint into SLAM.
The central question is whether a robot can attribute that inconsistency and
repair only the affected graph region without rewriting valid history.

This work contributes: (1) a five-state landmark health model combining visual,
temporal, and graph evidence; (2) immutable pose epochs and a transactional local
repair with independent safety gates; and (3) a reproducible Gazebo protocol with
physical failure injection, robust-graph comparators, deterministic replay, and
pre-registered claim thresholds. The claims are deliberately restricted to one
planar robot, one calibrated monocular camera, unique stationary Tag36h11 IDs,
and one moved-then-stationary landmark at a time.

\section{Related Work}
Robust graph estimation downweights or switches inconsistent measurements
\cite{sunderhauf2012switchable,agarwal2013dcs}, but
does not by itself distinguish physical landmark change from sensor or robot
faults. Dynamic-landmark SLAM models mobility, while change-detection systems
often discard observations without preserving map history
\cite{xiang2015moving,bescos2018dynaslam}. Fiducial factor-graph systems such as
TagSLAM \cite{pfrommer2019tagslam} provide the static-map foundation. Our method instead
attributes a persistent change, introduces a new pose epoch, and validates a
bounded repair against observations excluded from fitting. Multiple-position
landmark inference and dynamic-entity SLAM are close precedents
\cite{nielsen2024mcts,giberna2025dynemo}. Probabilistic lifelong-map
refinement further narrows generic persistence claims \cite{ali2026probper};
pose epochs alone are not claimed as novel.

\section{Method}
Each AprilTag observation includes calibrated corner pixels, image-quality
features, an SE(3) pose estimate, covariance, and factor-graph innovation. A
five-state hidden Markov model estimates healthy, moved, robot-fault, missing,
and occluded-or-degraded posteriors. A proposal requires repeated target
observations, two healthy covisible anchors, and multiple independent viewpoints.

For a proposed epoch, the system compares a landmark-motion hypothesis with a
camera-correction hypothesis. Three chronologically distributed viewpoints are
held out. The remaining observations initialize a new landmark variable and a
connected local solve. A transaction commits only when the movement hypothesis
wins, held-out pixel RMSE improves by at least 10\%, covariance is finite, the
candidate graph error decreases, and rollback restoration is verified.

\section{Experimental Protocol}
The study uses static, corridor, cluttered-office, and open-room Gazebo worlds,
with training, validation, and final-test roles fixed before recording. Thirteen
conditions cover healthy operation, camera noise, mild and severe robot faults,
missing, occluded, degraded, three translations, and three rotations. Primary
least-squares cells use 10 seeds; paired diagnosis and repair comparators use
5 seeds. Diagnosis is recorded in shadow mode before fitting a
model from training worlds only. The exact frozen model is then used for every
mutation-enabled repair trial.

The unit of statistical resampling is the trial/seed, not an individual frame.
We use 10,000 deterministic clustered bootstrap replicates. H1 requires paired
average-precision superiority, at most one false alarm per simulated hour, and
median detection within two revisits. H2 requires a lower 95\% confidence bound
of 10\% held-out improvement. H3 requires upper confidence bounds of 1.05 for
local/global error, 0.25 for graph fraction, and 0.50 for runtime. Safety requires
zero commits in every non-moved held-out condition. Robot ATE, RPE, and
failure-to-post-repair recovery are computed from independently aligned Gazebo
ground truth and remain unavailable rather than zero when no repair commits.

\section{Results}
__RESULT_TEXT__
\input{generated/results_table.tex}
\input{generated/class_table.tex}
\input{generated/comparator_table.tex}
\input{generated/claim_table.tex}
__MODEL_TABLE__
\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{generated/claim_gates.pdf}
\caption{Outcomes of the pre-registered aggregate claim gates. A failed gate is
reported as unsupported rather than omitted or converted to zero.}
\label{fig:gates}
\end{figure}

\section{Limitations}
The experiments are simulation-only and do not establish real-camera,
sim-to-real, multi-robot, duplicate-ID, continuously moving landmark, or
simultaneous-failure performance. Only six tag models and planar motion are
represented. A safety rejection is not repair efficacy, and missing or failed
runs remain part of the record. The generated claim audit is authoritative when
its outcome differs from qualitative examples.

\section{Conclusion}
We introduced graph-aware landmark diagnosis and a reversible, held-out-validated
local repair. The frozen study separates software execution, safe rejection, and
scientific support. The immutable artifacts and deterministic analysis make both
positive and negative outcomes reproducible.

\section*{Funding}
__FUNDING__

\section*{Acknowledgments}
__ACKNOWLEDGMENTS__

\bibliographystyle{IEEEtran}
\bibliography{references}
\end{document}
"""
    model_table = (r"\input{generated/model_validation_table.tex}"
                   if has_model_table else "")
    return (template.replace("__RESULT_TEXT__", result_text.replace("%", r"\%"))
            .replace("__MODEL_TABLE__", model_table)
            .replace("__AUTHOR__", author).replace("__FUNDING__", tex_escape(funding))
            .replace("__ACKNOWLEDGMENTS__", tex_escape(acknowledgments)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study_root", type=Path)
    parser.add_argument("--metadata", type=Path,
                        help="JSON with latex_author, funding, and acknowledgments")
    args = parser.parse_args()
    root = args.study_root.resolve()
    diagnosis = load(root / "diagnosis_artifacts" / "test_diagnosis_metrics.json")
    repair = load(root / "repair_artifacts" / "test_repair_metrics.json")
    trajectory = load(root / "repair_artifacts" / "test_trajectory_metrics.json")
    audit = load(root / "repair_artifacts" / "claim_audit.json")
    output = root / "manuscript"
    generated = output / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    write_results_table(generated / "results_table.tex", diagnosis, repair, trajectory)
    write_class_table(generated / "class_table.tex", diagnosis)
    write_comparator_table(generated / "comparator_table.tex", repair)
    write_claim_table(generated / "claim_table.tex", audit)
    model_table = root / "frozen_models" / "model_validation_table.tex"
    if model_table.exists():
        shutil.copy2(model_table, generated / model_table.name)
    write_figure(generated / "claim_gates.pdf", audit)
    metadata = load(args.metadata) if args.metadata else {}
    manuscript = manuscript_text(audit, metadata, model_table.exists())
    (output / "main.tex").write_text(manuscript)
    missing = [name for name in ("latex_author", "funding", "acknowledgments")
               if not metadata.get(name)]
    (output / "submission_readiness.json").write_text(json.dumps({
        "schema_version": 1, "ready": not missing, "missing_metadata": missing,
        "simulation_only_claim_required": True,
        "real_time_execution_demonstrated": False}, indent=2) + "\n")
    (output / "references.bib").write_text(r"""@inproceedings{sunderhauf2012switchable,
  author={N. S\"underhauf and P. Protzel}, title={Switchable Constraints for Robust Pose Graph SLAM},
  booktitle={Proc. IEEE/RSJ Int. Conf. Intelligent Robots and Systems}, year={2012}}
@inproceedings{agarwal2013dcs,
  author={P. Agarwal and G. D. Tipaldi and L. Spinello and C. Stachniss and W. Burgard},
  title={Robust Map Optimization using Dynamic Covariance Scaling},
  booktitle={Proc. IEEE Int. Conf. Robotics and Automation}, year={2013}}
@article{pfrommer2019tagslam,
  author={B. Pfrommer and K. Daniilidis}, title={TagSLAM: Robust SLAM with Fiducial Markers},
  journal={arXiv preprint arXiv:1907.00226}, year={2019}}
@inproceedings{xiang2015moving,
  author={Z. Xiang and others}, title={Robust Graph SLAM with Moving Landmarks},
  booktitle={Proc. IEEE/RSJ Int. Conf. Intelligent Robots and Systems}, year={2015}}
@inproceedings{bescos2018dynaslam,
  author={B. Bescos and J. M. F\'acil and J. Civera and J. Neira},
  title={DynaSLAM: Tracking, Mapping, and Inpainting in Dynamic Scenes},
  booktitle={IEEE Robotics and Automation Letters}, year={2018}}
@article{nielsen2024mcts,
  author={K. Nielsen and G. Hendeby},
  title={Hypothesis Selection with Monte Carlo Tree Search for Feature-Based SLAM in Non-Static Environments},
  journal={International Journal of Robotics Research}, year={2024},
  doi={10.1177/02783649231215095}}
@article{giberna2025dynemo,
  author={M. Giberna and M. Shaheer and M. Fernandez-Cortizas and J. A. Millan-Romera and J. L. Sanchez-Lopez and H. Voos},
  title={DYNEMO-SLAM: Dynamic Entity and Motion-Aware 3D Scene Graph SLAM},
  journal={arXiv preprint arXiv:2503.02050}, year={2025}}
@article{ali2026probper,
  author={W. Ali and Y. Cai and P. Jensfelt and T.-M. Nguyen},
  title={ProbPer-LiLo: Probabilistic Persistency Modeling for Life-Long Mapping},
  journal={IEEE Robotics and Automation Letters}, volume={11}, number={3},
  pages={2530--2537}, year={2026}, doi={10.1109/LRA.2026.3653311}}
""")
    (output / "Makefile").write_text("""all: manuscript.pdf
manuscript.pdf: main.tex references.bib generated/results_table.tex generated/class_table.tex generated/comparator_table.tex generated/claim_table.tex
\tlatexmk -pdf -interaction=nonstopmode -halt-on-error -jobname=manuscript main.tex
check: manuscript.pdf
\tpython3 check_manuscript.py manuscript.pdf
clean:
\tlatexmk -C -jobname=manuscript main.tex
""")
    shutil.copy2(Path(__file__).with_name("check_manuscript.py"),
                 output / "check_manuscript.py")
    atomic = {"claim_audit": audit, "diagnosis_metrics": diagnosis,
              "repair_metrics": repair, "trajectory_metrics": trajectory}
    (generated / "study_summary.json").write_text(json.dumps(atomic, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
