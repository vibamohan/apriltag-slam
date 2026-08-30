#include "robot_mapping/diagnostic_coordinator.hpp"

/* Converts backend-wide factor diagnostics into landmark groups and marks which
 * groups gained observations since their last publication. Prefit innovation,
 * rather than optimized residual alone, determines newly inconsistent tags. */

namespace robot_mapping {

DiagnosticBatch DiagnosticCoordinator::prepare(
    const GtsamBackend& backend, const std::unordered_map<gtsam::Key, int>& tags,
    const std::unordered_map<std::size_t, double>& prefit_innovation_by_factor,
    double innovation_threshold) const {
  DiagnosticBatch batch;
  // Recover landmark ownership by finding a registered tag key on each factor.
  for (const auto& diagnostic : backend.factor_diagnostics()) {
    int landmark_id = -1;
    for (const auto key : diagnostic.keys) {
      const auto tag = tags.find(key);
      if (tag != tags.end()) landmark_id = tag->second;
    }
    if (landmark_id >= 0 && diagnostic.whitened_residual.size() == 6)
      batch.groups[landmark_id].push_back(diagnostic);
  }
  for (const auto& [landmark_id, group] : batch.groups) {
    const auto previous = published_size(landmark_id);
    if (previous == group.size()) continue;
    batch.observed_landmarks.insert(landmark_id);
    for (std::size_t index = previous; index < group.size(); ++index) {
      const auto innovation = prefit_innovation_by_factor.find(group[index].factor_index);
      if (innovation != prefit_innovation_by_factor.end() &&
          innovation->second > innovation_threshold) {
        batch.inconsistent_landmarks.insert(landmark_id);
        break;
      }
    }
  }
  return batch;
}

std::size_t DiagnosticCoordinator::published_size(int landmark_id) const {
  const auto found = published_group_sizes_.find(landmark_id);
  return found == published_group_sizes_.end() ? 0 : found->second;
}

void DiagnosticCoordinator::mark_published(int landmark_id, std::size_t group_size) {
  published_group_sizes_[landmark_id] = group_size;
}

}  // namespace robot_mapping
