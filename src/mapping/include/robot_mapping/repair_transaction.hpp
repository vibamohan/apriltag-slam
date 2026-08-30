#pragma once

// Final fail-closed transaction gate. RepairEvidence contains facts established
// independently by diagnosis/planning; commit_repair is the sole mutation step.

#include <cstddef>
#include <string>

namespace robot_mapping {

class GtsamBackend;
struct GraphSnapshot;

struct RepairEvidence {
  bool stale{};
  std::size_t anchor_count{};
  std::size_t anchor_supported_viewpoint_count{};
  bool movement_hypothesis_wins{};
  bool covariance_valid{true};
  bool held_out_validation_passed{true};
  bool requires_epoch{true};
  double translation{};
  double rotation{};
};

struct RepairValidation {
  bool accepted{};
  std::string reason;
  bool rollback_verified{};
};

RepairValidation commit_repair(GtsamBackend& live, const GraphSnapshot& baseline,
                               const GraphSnapshot& candidate, const RepairEvidence& evidence);

}  // namespace robot_mapping
