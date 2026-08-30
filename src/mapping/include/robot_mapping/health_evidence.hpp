#pragma once

// Pure geometric causal classifier: separates target-local displacement from
// inconsistency shared across landmarks and exposes quality/visibility helpers.

#include <array>
#include <cstdint>
#include <vector>

namespace robot_mapping {

struct HealthEvidenceThresholds {
  double residual{};
  double single_neighbor_residual{};
  double incoherent_candidate_residual{};
  double maximum_single_neighbor_dispersion{};
  double minimum_moved_candidate_dispersion{};
  double minimum_moved_translation{};
  double minimum_moved_rotation{};
  double maximum_target_local_neighbor_inconsistency{};
  double minimum_robot_fault_neighbor_inconsistency{};
  std::uint32_t minimum_moved_viewpoints{};
  std::uint32_t minimum_robot_fault_neighbors{2};
};

struct DiagnosticSignals {
  double innovation{};
  std::uint32_t independent_viewpoints{};
  std::uint32_t inconsistent_neighbors{};
  double neighbor_inconsistency{};
  double candidate_pose_dispersion{};
  double candidate_reference_translation{};
  double candidate_reference_rotation{};
};

struct ClassifiedEvidence {
  double supported_innovation{};
  double supported_neighbor_inconsistency{};
  bool target_local_geometry{};
  bool target_local_displacement{};
  bool shared_robot_fault{};
};

ClassifiedEvidence classify_evidence(const DiagnosticSignals& signals,
                                     const HealthEvidenceThresholds& thresholds);

double candidate_movement_score(const DiagnosticSignals& signals,
                                const HealthEvidenceThresholds& thresholds);
bool candidate_dominates_peer_motion(double target_score, double strongest_peer_score,
                                     double minimum_ratio);
double candidate_translation_spread(
    const std::vector<std::array<double, 3>>& candidate_translations);

double observation_quality(double detection_margin, double projected_area);
double visibility_detection_probability(double projected_area, double incidence_angle);

}  // namespace robot_mapping
