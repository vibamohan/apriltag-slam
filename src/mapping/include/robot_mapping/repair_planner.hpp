#pragma once

// Data contract for isolated repair experiments: request evidence, candidate
// graph, local/global metrics, held-out validation, and locality/safety results.

#include <gtsam/geometry/Pose3.h>

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include "robot_mapping/gtsam_backend.hpp"

namespace robot_mapping {

struct RepairPlanRequest {
  std::uint64_t landmark_id{};
  std::uint32_t proposed_epoch{};
  gtsam::Pose3 proposed_pose;
  gtsam::Pose3 reference_pose;
  std::vector<std::string> observation_ids;
  std::vector<std::uint64_t> adjustable_robot_pose_indices;
  std::vector<int> anchor_landmark_ids;
  std::vector<gtsam::Pose3> anchor_landmark_reference_poses;
};

struct RepairPlan {
  GraphSnapshot baseline;
  GraphSnapshot candidate;
  std::unordered_set<gtsam::Key> adjustable_keys;
  OptimizationSummary local_summary;
  OptimizationSummary global_summary;
  double global_oracle_error{};
  double local_oracle_comparable_error{};
  double held_out_error_before{};
  double held_out_prediction_error{};
  double held_out_pixel_rmse_before{};
  double held_out_pixel_rmse_after{};
  std::size_t held_out_observation_count{};
  bool held_out_validation_passed{};
  double boundary_error_increase{};
  double unaffected_state_drift{};
  bool covariance_valid{};
  bool movement_hypothesis_wins{};
  bool creates_epoch{};
  gtsam::Key repaired_landmark_key{};
  std::string repair_strategy;
  std::string region_policy;
  gtsam::Pose3 optimized_landmark_pose;
};

struct RepairPlannerOptions {
  double corner_sigma_pixels{1.5};
  double movement_hypothesis_ratio{0.9};
  double held_out_improvement_ratio{0.9};
  double maximum_held_out_pixel_rmse{10.0};
  double boundary_prior_sigma{1e-6};
  double hypothesis_robot_pose_sigma{0.02};
  double minimum_viewpoint_translation{0.03};
  double minimum_viewpoint_rotation{0.02};
  double maximum_local_factor_fraction{0.35};
  std::size_t minimum_held_out_viewpoints{3};
  std::string repair_strategy{"new_landmark_epoch"};
  std::string region_policy{"connected_poses"};
};

void validate_repair_planner_options(const RepairPlannerOptions& options);

class RepairPlanner {
 public:
  explicit RepairPlanner(RepairPlannerOptions options = {});
  RepairPlan create(const GtsamBackend& backend, const RepairPlanRequest& request) const;

 private:
  RepairPlannerOptions options_;
};

}  // namespace robot_mapping
