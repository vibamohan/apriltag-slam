#include "robot_mapping/health_evidence.hpp"

/* Pure causal feature logic. classify_evidence applies the deliberately
 * separated target-local and robot-fault regions; the remaining helpers score
 * peer dominance, temporal candidate spread, detector quality, and visibility.
 * Keeping these functions ROS-free makes every threshold interaction testable. */

#include <algorithm>
#include <cmath>

namespace robot_mapping {

ClassifiedEvidence classify_evidence(const DiagnosticSignals& signals,
                                     const HealthEvidenceThresholds& thresholds) {
  // Start unsupported; only explicit causal gates copy innovation into evidence.
  ClassifiedEvidence result;
  const bool coherent_candidate =
      signals.candidate_pose_dispersion <= thresholds.maximum_single_neighbor_dispersion;
  const bool material_candidate_change =
      signals.candidate_reference_translation >= thresholds.minimum_moved_translation ||
      signals.candidate_reference_rotation >= thresholds.minimum_moved_rotation ||
      // At very large innovations the local pose fit can remain near its
      // reference basin even though repeated independent views contradict it.
      // Require at least half-scale geometric change so covariance-amplified
      // millimetric drift cannot use this escape. Cross-landmark consensus
      // still overrides robot-pose faults.
      (signals.innovation > thresholds.incoherent_candidate_residual &&
       (signals.candidate_reference_translation >= .5 * thresholds.minimum_moved_translation ||
        signals.candidate_reference_rotation >= .5 * thresholds.minimum_moved_rotation));
  result.target_local_geometry =
      signals.innovation > thresholds.residual &&
      signals.independent_viewpoints >= thresholds.minimum_moved_viewpoints &&
      signals.candidate_pose_dispersion >= thresholds.minimum_moved_candidate_dispersion &&
      material_candidate_change &&
      (coherent_candidate || signals.innovation > thresholds.incoherent_candidate_residual);
  result.target_local_displacement =
      result.target_local_geometry &&
      signals.neighbor_inconsistency < thresholds.maximum_target_local_neighbor_inconsistency;
  // A displaced target can acquire inconsistent neighbours through shared
  // optimized poses. Q9 separates it from a global robot fault by fraction:
  // Focused Q10 evidence showed affected targets at 0.0--0.5 after shared-pose
  // propagation, while supported healthy anchors and global-fault rows begin
  // at 0.75. Keep a strict gap between the two causal regions.
  result.shared_robot_fault =
      signals.innovation > thresholds.residual &&
      signals.inconsistent_neighbors >= thresholds.minimum_robot_fault_neighbors &&
      signals.neighbor_inconsistency >= thresholds.minimum_robot_fault_neighbor_inconsistency;
  if (result.target_local_displacement || result.shared_robot_fault)
    result.supported_innovation = signals.innovation;
  if (result.shared_robot_fault)
    result.supported_neighbor_inconsistency = signals.neighbor_inconsistency;
  return result;
}

double candidate_movement_score(const DiagnosticSignals& signals,
                                const HealthEvidenceThresholds& thresholds) {
  return std::max(signals.candidate_reference_translation / thresholds.minimum_moved_translation,
                  signals.candidate_reference_rotation / thresholds.minimum_moved_rotation);
}

bool candidate_dominates_peer_motion(double target_score, double strongest_peer_score,
                                     double minimum_ratio) {
  return target_score >= 1. && strongest_peer_score > 0. && minimum_ratio > 1. &&
         target_score >= minimum_ratio * strongest_peer_score;
}

double candidate_translation_spread(
    const std::vector<std::array<double, 3>>& candidate_translations) {
  // Empty history has no measurable spread; callers separately require window size.
  if (candidate_translations.empty()) return 0.;
  std::array<double, 3> center{};
  for (const auto& candidate : candidate_translations) {
    for (std::size_t axis = 0; axis < center.size(); ++axis) center[axis] += candidate[axis];
  }
  for (auto& value : center) value /= static_cast<double>(candidate_translations.size());
  double maximum = 0.;
  for (const auto& candidate : candidate_translations) {
    double squared = 0.;
    for (std::size_t axis = 0; axis < center.size(); ++axis) {
      const double delta = candidate[axis] - center[axis];
      squared += delta * delta;
    }
    maximum = std::max(maximum, std::sqrt(squared));
  }
  return maximum;
}

double observation_quality(double detection_margin, double projected_area) {
  return std::clamp((detection_margin / 50. + projected_area / 800.) / 2., 0., 1.);
}

double visibility_detection_probability(double projected_area, double incidence_angle) {
  const double area = std::clamp(projected_area / 400., 0., 1.);
  const double angle = std::max(0., std::cos(incidence_angle));
  return area * angle;
}

}  // namespace robot_mapping
