#pragma once

// Independent scoring utilities for robust pose fitting, causal hypotheses,
// held-out pixel reprojection, and local-region boundary damage.

#include <gtsam/inference/Key.h>

#include <cstddef>
#include <string>
#include <unordered_set>
#include <vector>

#include "robot_mapping/repair_planner.hpp"

namespace robot_mapping {

struct HeldOutError {
  double objective;
  double pixel_rmse;
  std::size_t count{};
};

class RepairScoring {
 public:
  static gtsam::Pose3 robust_pose_mean(const std::vector<gtsam::Pose3>& poses);
  static double hypothesis(const GraphSnapshot& snapshot, const RepairPlanRequest& request,
                           bool camera_hypothesis, double corner_sigma_pixels,
                           double robot_pose_sigma, gtsam::Pose3* optimized_landmark = nullptr);
  static HeldOutError held_out(const GraphSnapshot& snapshot, const RepairPlanRequest& request,
                               const std::unordered_set<std::string>& held_out_ids,
                               gtsam::Key landmark_key, double corner_sigma_pixels);
  static double boundary_error_increase(const GraphSnapshot& before, const GraphSnapshot& after,
                                        const std::unordered_set<gtsam::Key>& adjustable_keys);
};

}  // namespace robot_mapping
