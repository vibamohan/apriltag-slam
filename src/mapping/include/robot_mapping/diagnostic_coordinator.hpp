#pragma once

// Groups whitened factor residuals by landmark and tracks the portion already
// published, ensuring each observation drives at most one sequential update.

#include <cstddef>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "robot_mapping/gtsam_backend.hpp"

namespace robot_mapping {

using DiagnosticGroups = std::unordered_map<int, std::vector<FactorDiagnostic>>;

struct DiagnosticBatch {
  DiagnosticGroups groups;
  std::unordered_set<int> observed_landmarks;
  std::unordered_set<int> inconsistent_landmarks;
};

class DiagnosticCoordinator {
 public:
  DiagnosticBatch prepare(
      const GtsamBackend& backend, const std::unordered_map<gtsam::Key, int>& tags,
      const std::unordered_map<std::size_t, double>& prefit_innovation_by_factor,
      double innovation_threshold) const;
  std::size_t published_size(int landmark_id) const;
  void mark_published(int landmark_id, std::size_t group_size);

 private:
  std::unordered_map<int, std::size_t> published_group_sizes_;
};

}  // namespace robot_mapping
