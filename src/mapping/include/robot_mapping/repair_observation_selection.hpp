#pragma once

// Deterministically partitions proposed observations into fit data and
// chronological, geometrically distinct, preferably anchor-supported holdouts.

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_set>

#include "robot_mapping/repair_planner.hpp"

namespace robot_mapping {

struct RepairObservationSelection {
  RepairPlanRequest fit_request;
  std::unordered_set<std::string> held_out_ids;
  std::unordered_set<std::uint64_t> held_out_viewpoints;
};

RepairObservationSelection select_repair_observations(const GraphSnapshot& snapshot,
                                                      const RepairPlanRequest& request,
                                                      std::size_t minimum_held_out_viewpoints,
                                                      double minimum_viewpoint_translation,
                                                      double minimum_viewpoint_rotation);

}  // namespace robot_mapping
