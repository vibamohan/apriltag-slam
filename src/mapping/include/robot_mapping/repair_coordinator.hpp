#pragma once

// Service-layer orchestration that translates a wire proposal into a plan,
// validates/commits it, and returns a complete reproducible status record.

#include "robot_interfaces/msg/repair_proposal.hpp"
#include "robot_interfaces/msg/repair_status.hpp"
#include "robot_mapping/gtsam_backend.hpp"
#include "robot_mapping/repair_planner.hpp"

namespace robot_mapping {

struct CoordinatedRepair {
  robot_interfaces::msg::RepairStatus status;
  RepairPlan plan;
  bool accepted{};
};

class RepairCoordinator {
 public:
  RepairCoordinator(GtsamBackend& backend, RepairPlanner& planner, bool mutation_enabled)
      : backend_(backend), planner_(planner), mutation_enabled_(mutation_enabled) {}
  CoordinatedRepair execute(const robot_interfaces::msg::RepairProposal& proposal) const;

 private:
  GtsamBackend& backend_;
  RepairPlanner& planner_;
  bool mutation_enabled_;
};

}  // namespace robot_mapping
