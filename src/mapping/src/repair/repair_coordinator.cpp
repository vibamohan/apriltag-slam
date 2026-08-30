#include "robot_mapping/repair_coordinator.hpp"

/* Wire-to-domain orchestration for one repair request. It validates cheap
 * preconditions, translates ROS poses into GTSAM, invokes the isolated planner,
 * constructs transaction evidence, commits if safe, and always fills a detailed
 * status message without leaking exceptions through the ROS service. */

#include <chrono>
#include <stdexcept>

#include "robot_mapping/pose_conversions.hpp"
#include "robot_mapping/repair_transaction.hpp"

namespace robot_mapping {

CoordinatedRepair RepairCoordinator::execute(
    const robot_interfaces::msg::RepairProposal& proposal) const {
  // Wall-clock duration is operational metadata, not simulated scientific time.
  const auto started = std::chrono::steady_clock::now();
  const auto version_before = backend_.map_version();
  CoordinatedRepair output;
  auto& status = output.status;
  status.schema_version = 3;
  status.run_id = proposal.run_id;
  status.proposal_id = proposal.proposal_id;
  status.region_policy = "pending";
  status.repair_strategy = "pending";
  status.source_snapshot_id = proposal.source_snapshot_id;
  status.source_map_version = proposal.source_map_version;
  status.affected_landmark_ids = {proposal.landmark_id};
  status.affected_factor_ids = proposal.affected_factor_ids;
  try {
    if (!mutation_enabled_) throw std::invalid_argument("graph mutation disabled (shadow mode)");
    if (proposal.source_map_version != backend_.map_version())
      throw std::invalid_argument("stale proposal map version");
    if (proposal.landmark_id < 0)
      throw std::invalid_argument("repair landmark ID must be nonnegative");
    RepairPlanRequest request;
    request.landmark_id = static_cast<std::uint64_t>(proposal.landmark_id);
    request.proposed_epoch = proposal.proposed_epoch;
    request.proposed_pose = to_pose3(proposal.proposed_pose);
    request.reference_pose = to_pose3(proposal.old_pose);
    request.observation_ids = proposal.observation_ids;
    request.adjustable_robot_pose_indices = proposal.adjustable_robot_pose_indices;
    request.anchor_landmark_ids = proposal.anchor_landmark_ids;
    for (const auto& pose : proposal.anchor_landmark_reference_poses)
      request.anchor_landmark_reference_poses.push_back(to_pose3(pose));
    output.plan = planner_.create(backend_, request);
    const auto& plan = output.plan;
    status.region_policy = plan.region_policy;
    status.repair_strategy = plan.repair_strategy;
    const auto delta =
        gtsam::Pose3::Logmap(to_pose3(proposal.old_pose).between(plan.optimized_landmark_pose));
    RepairEvidence evidence;
    evidence.stale = proposal.source_map_version != backend_.map_version();
    evidence.anchor_count = proposal.anchor_landmark_ids.size();
    evidence.anchor_supported_viewpoint_count = proposal.anchor_supported_viewpoint_count;
    evidence.movement_hypothesis_wins = plan.movement_hypothesis_wins;
    evidence.covariance_valid = plan.covariance_valid;
    evidence.held_out_validation_passed = plan.held_out_validation_passed;
    evidence.requires_epoch = plan.creates_epoch;
    evidence.translation = delta.head<3>().norm();
    evidence.rotation = delta.tail<3>().norm();
    const auto result = commit_repair(backend_, plan.baseline, plan.candidate, evidence);
    status.error_before = plan.baseline.graph.error(plan.baseline.values);
    status.error_after = plan.local_oracle_comparable_error;
    status.region_pose_count = plan.adjustable_keys.size();
    status.region_factor_count = plan.local_summary.factor_count;
    status.global_factor_count = plan.global_summary.factor_count;
    status.healthy_anchor_count = proposal.anchor_landmark_ids.size();
    status.anchor_supported_viewpoint_count = proposal.anchor_supported_viewpoint_count;
    status.global_oracle_error = plan.global_oracle_error;
    status.held_out_error_before = plan.held_out_error_before;
    status.held_out_prediction_error = plan.held_out_prediction_error;
    status.held_out_pixel_rmse_before = plan.held_out_pixel_rmse_before;
    status.held_out_pixel_rmse_after = plan.held_out_pixel_rmse_after;
    status.held_out_observation_count = plan.held_out_observation_count;
    status.boundary_error_increase = plan.boundary_error_increase;
    status.unaffected_state_drift = plan.unaffected_state_drift;
    status.covariance_valid = plan.covariance_valid;
    status.local_optimization_seconds = plan.local_summary.duration_seconds;
    status.global_optimization_seconds = plan.global_summary.duration_seconds;
    status.rollback_verified = result.rollback_verified;
    status.detail = result.reason;
    output.accepted = result.accepted;
    status.state = result.accepted ? robot_interfaces::msg::RepairStatus::COMMITTED
                                   : robot_interfaces::msg::RepairStatus::REJECTED;
    status.committed_map_version = backend_.map_version();
  } catch (const std::exception& error) {
    status.state = robot_interfaces::msg::RepairStatus::REJECTED;
    status.detail = error.what();
    status.committed_map_version = backend_.map_version();
    status.rollback_verified = backend_.map_version() == version_before;
  }
  status.duration_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  return output;
}

}  // namespace robot_mapping
