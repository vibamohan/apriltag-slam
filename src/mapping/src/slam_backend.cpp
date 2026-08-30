#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gtsam/inference/Symbol.h"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "robot_interfaces/msg/graph_diagnostic.hpp"
#include "robot_interfaces/msg/landmark_observation.hpp"
#include "robot_interfaces/msg/visibility_expectation.hpp"
#include "robot_interfaces/srv/commit_repair.hpp"
#include "robot_mapping/diagnostic_coordinator.hpp"
#include "robot_mapping/graph_update_coordinator.hpp"
#include "robot_mapping/gtsam_backend.hpp"
#include "robot_mapping/pose_conversions.hpp"
#include "robot_mapping/repair_coordinator.hpp"
#include "robot_mapping/repair_planner.hpp"
#include "robot_mapping/repair_scoring.hpp"
#include "robot_mapping/repair_transaction.hpp"
#include "robot_mapping/switchable_tag_observation_factor.hpp"
#include "robot_mapping/tag_observation_factor.hpp"

/*
 * LINE-BY-LINE READING MAP
 * ------------------------
 * SlamBackendNode is the online coordinator around GtsamBackend.  Its
 * constructor declares graph, diagnosis-reference, and repair parameters,
 * builds publishers/subscribers, and exposes the only graph-mutation service.
 * on_odom creates trajectory nodes and publishes expected tag visibility.
 * on_obs initializes/tag-associates measurements, computes pre-fit innovation
 * against a guarded epoch reference, inserts a factor, and periodically solves.
 * publish converts newly added factors into causal GraphDiagnostic messages.
 * on_repair delegates to the planner/transaction stack and, after a successful
 * epoch commit, updates all active-key and reference bookkeeping.
 *
 * The guarded reference is the key invariant in this file: health evidence is
 * measured before joint optimization can move robot or tag variables and hide
 * the original inconsistency.  During warm-up it follows a bounded SE(3) mean;
 * afterward only already-consistent observations may move it slowly.
 */
namespace robot_mapping {
class SlamBackendNode final : public rclcpp::Node {
 public:
  SlamBackendNode()
      : Node("slam_backend"), run_id_(declare_parameter<std::string>("run_id", "unset")) {
    // Default to shadow mode so experiments diagnose without changing the map.
    mutation_enabled_ = declare_parameter<bool>("mutation_enabled", false);
    optimize_every_ = declare_parameter<int>("optimize_every_observations", 5);
    health_reference_warmup_observations_ =
        declare_parameter<int>("health_reference_warmup_observations", 6);
    if (health_reference_warmup_observations_ < 2)
      throw std::invalid_argument("health reference warmup must be at least two observations");
    robust_model_ = declare_parameter<std::string>("observation_robust_model", "least_squares");
    robust_scale_ = declare_parameter<double>("observation_robust_scale", 1.0);
    RepairPlannerOptions planner_options;
    planner_options.corner_sigma_pixels =
        declare_parameter<double>("repair_corner_sigma_pixels", 1.5);
    planner_options.movement_hypothesis_ratio =
        declare_parameter<double>("repair_movement_hypothesis_ratio", 0.9);
    planner_options.held_out_improvement_ratio =
        declare_parameter<double>("repair_held_out_improvement_ratio", 0.50);
    planner_options.maximum_held_out_pixel_rmse =
        declare_parameter<double>("repair_maximum_held_out_pixel_rmse", 10.0);
    planner_options.boundary_prior_sigma =
        declare_parameter<double>("repair_boundary_prior_sigma", 1e-6);
    planner_options.hypothesis_robot_pose_sigma =
        declare_parameter<double>("repair_hypothesis_robot_pose_sigma", 0.02);
    minimum_viewpoint_translation_ =
        declare_parameter<double>("repair_minimum_viewpoint_translation", 0.03);
    minimum_viewpoint_rotation_ =
        declare_parameter<double>("repair_minimum_viewpoint_rotation", 0.02);
    health_minimum_viewpoint_translation_ =
        declare_parameter<double>("health_minimum_viewpoint_translation", 0.0);
    health_minimum_viewpoint_rotation_ =
        declare_parameter<double>("health_minimum_viewpoint_rotation", 0.0);
    health_candidate_residual_threshold_ =
        declare_parameter<double>("health_candidate_residual_threshold", 3.0);
    health_reference_update_gain_ = declare_parameter<double>("health_reference_update_gain", 0.1);
    health_candidate_minimum_translation_ =
        declare_parameter<double>("health_candidate_minimum_translation", 0.035);
    health_candidate_minimum_rotation_ =
        declare_parameter<double>("health_candidate_minimum_rotation", 0.045);
    if (health_candidate_residual_threshold_ <= 0. || health_reference_update_gain_ <= 0. ||
        health_reference_update_gain_ > 1. || health_minimum_viewpoint_translation_ < 0. ||
        health_minimum_viewpoint_rotation_ < 0. || health_candidate_minimum_translation_ <= 0. ||
        health_candidate_minimum_rotation_ <= 0.)
      throw std::invalid_argument("health candidate thresholds must be positive");
    planner_options.minimum_viewpoint_translation = minimum_viewpoint_translation_;
    planner_options.minimum_viewpoint_rotation = minimum_viewpoint_rotation_;
    planner_options.maximum_local_factor_fraction =
        declare_parameter<double>("repair_maximum_local_factor_fraction", 0.35);
    planner_options.minimum_held_out_viewpoints =
        static_cast<std::size_t>(declare_parameter<int>("repair_minimum_held_out_viewpoints", 3));
    planner_options.repair_strategy =
        declare_parameter<std::string>("repair_strategy", "new_landmark_epoch");
    planner_options.region_policy =
        declare_parameter<std::string>("repair_region_policy", "connected_poses");
    planner_ = RepairPlanner(planner_options);
    auto e =
        declare_parameter<std::vector<double>>("base_camera_xyz_rpy", {0., 0., 0., 0., 0., 0.});
    base_camera_ =
        gtsam::Pose3(gtsam::Rot3::RzRyRx(e[3], e[4], e[5]), gtsam::Point3(e[0], e[1], e[2]));
    diagnostic_pub_ =
        create_publisher<robot_interfaces::msg::GraphDiagnostic>("graph_diagnostics", 20);
    map_odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("map_odom", 20);
    visibility_pub_ = create_publisher<robot_interfaces::msg::VisibilityExpectation>(
        "visibility_expectations", 20);
    odom_ = create_subscription<nav_msgs::msg::Odometry>(
        "odom", 50, [this](const nav_msgs::msg::Odometry::SharedPtr m) { on_odom(*m); });
    obs_ = create_subscription<robot_interfaces::msg::LandmarkObservation>(
        "landmark_observations", 100,
        [this](const robot_interfaces::msg::LandmarkObservation::SharedPtr m) { on_obs(*m); });
    repair_ = create_service<robot_interfaces::srv::CommitRepair>(
        "commit_landmark_repair",
        [this](const robot_interfaces::srv::CommitRepair::Request::SharedPtr q,
               robot_interfaces::srv::CommitRepair::Response::SharedPtr r) {
          on_repair(q->proposal, r->result);
        });
  }

 private:
  void on_odom(const nav_msgs::msg::Odometry& m) {
    // Convert full ROS pose to the planar state used for the robot trajectory.
    auto p = to_pose2(m.pose.pose);
    try {
      graph_updates_.add_odometry(backend_, p);
      publish_visibility(m.header.stamp);
    } catch (const std::exception& e) {
      RCLCPP_WARN(get_logger(), "odometry rejected: %s", e.what());
    }
  }
  void publish_visibility(const builtin_interfaces::msg::Time& stamp) {
    // Silence is evidence only when predicted geometry says a tag should be seen.
    if (active_tag_keys_.empty()) return;
    auto values = backend_.snapshot().values;
    // map->camera = map->base composed with calibrated base->camera.
    auto map_camera = graph_updates_.map_base_pose().compose(base_camera_);
    for (const auto& [id, key] : active_tag_keys_) {
      if (!values.exists(key)) continue;
      auto camera_tag = map_camera.between(values.at<gtsam::Pose3>(key));
      double range = camera_tag.translation().norm(), z = camera_tag.z();
      robot_interfaces::msg::VisibilityExpectation m;
      m.schema_version = 2;
      m.run_id = run_id_;
      m.landmark_id = id;
      m.predicted_range = range;
      if (range > 0.) {
        const auto normal = camera_tag.rotation().matrix().col(2);
        const auto direction = camera_tag.translation() / range;
        m.predicted_incidence_angle =
            std::acos(std::clamp(std::abs(normal.dot(direction)), 0., 1.));
      }
      m.predicted_projected_area = z > 0 ? std::pow(554.0 * .2 / z, 2) : 0;
      m.observation_expected =
          z > .2 && m.predicted_projected_area > 400 && m.predicted_incidence_angle < 1.35 &&
          std::abs(camera_tag.x() / z) < .58 && std::abs(camera_tag.y() / z) < .43;
      m.robot_pose_index = graph_updates_.pose_index();
      m.map_version = backend_.map_version();
      m.timestamp = stamp;
      visibility_pub_->publish(m);
    }
  }
  void on_obs(const robot_interfaces::msg::LandmarkObservation& m) {
    // A tag factor cannot exist until odometry has created its robot-pose endpoint.
    if (!graph_updates_.initialized()) return;
    try {
      auto measured = to_pose3(m.relative_pose);
      // New observations attach to the currently active physical tag epoch.
      const auto epoch = active_epochs_.count(m.id) ? active_epochs_.at(m.id) : 0U;
      auto key = GtsamBackend::landmark_epoch_key(m.id, epoch);
      if (!backend_.contains(key)) {
        const auto initial_pose =
            graph_updates_.map_base_pose().compose(base_camera_).compose(measured);
        backend_.add_landmark_initial(m.id, initial_pose);
        health_reference_pose_[key] = initial_pose;
        health_reference_observation_count_[key] = 1;
      }
      std::array<double, 6> s{.08, .08, .12, .08, .08, .05};
      for (size_t i = 0; i < 6; ++i) {
        double v = m.covariance[i * 6 + i];
        if (std::isfinite(v) && v > 1e-12) s[i] = std::sqrt(v);
      }
      // Compute fault evidence before graph coupling can redistribute the error.
      double prefit_innovation = 0.;
      if (health_reference_pose_.count(key)) {
        const auto measured_map_tag =
            graph_updates_.map_base_pose().compose(base_camera_).compose(measured);
        auto& reference_count = health_reference_observation_count_[key];
        if (reference_count < static_cast<std::size_t>(health_reference_warmup_observations_)) {
          // Stabilize the initial epoch reference from a bounded running
          // SE(3) mean instead of freezing the first monocular pose estimate.
          const auto reference_delta =
              gtsam::Pose3::Logmap(health_reference_pose_.at(key).between(measured_map_tag));
          ++reference_count;
          health_reference_pose_[key] = health_reference_pose_.at(key).compose(
              gtsam::Pose3::Expmap(reference_delta / static_cast<double>(reference_count)));
        }
        // Health evidence is relative to a guarded epoch reference, not the
        // jointly optimized landmark pose. After warmup, only observations
        // already consistent with the reference may update it. This follows
        // ordinary estimator convergence without allowing an abrupt landmark
        // displacement to redefine its own healthy baseline.
        const auto delta =
            gtsam::Pose3::Logmap(health_reference_pose_.at(key).between(measured_map_tag));
        for (std::size_t i = 0; i < 3; ++i) {
          prefit_innovation += std::pow(delta[i + 3] / s[i], 2);
          prefit_innovation += std::pow(delta[i] / s[i + 3], 2);
        }
        if (reference_count >= static_cast<std::size_t>(health_reference_warmup_observations_) &&
            prefit_innovation <= health_candidate_residual_threshold_) {
          health_reference_pose_[key] = health_reference_pose_.at(key).compose(
              gtsam::Pose3::Expmap(health_reference_update_gain_ * delta));
        }
      }
      // Insert geometry and retain raw corners/calibration for independent repair scoring.
      backend_.add_tag_observation(
          graph_updates_.pose_index(), m.id, measured, base_camera_, s, m.observation_id, epoch,
          robust_model_, robust_scale_, m.image_corners, m.camera_matrix, m.distortion_coefficients,
          m.tag_size,
          static_cast<std::int64_t>(m.timestamp.sec) * 1000000000LL + m.timestamp.nanosec);
      prefit_innovation_by_factor_[backend_.observation_records().back().factor_index] =
          prefit_innovation;
      tags_[key] = m.id;
      active_tag_keys_[m.id] = key;
      stamp_ = m.timestamp;
      if (++since_ >= optimize_every_) {
        backend_.optimize();
        since_ = 0;
        publish();
      }
    } catch (const std::exception& e) {
      RCLCPP_WARN(get_logger(), "observation rejected: %s", e.what());
    }
  }
  void on_repair(const robot_interfaces::msg::RepairProposal& p,
                 robot_interfaces::msg::RepairStatus& status) {
    auto result = RepairCoordinator(backend_, planner_, mutation_enabled_).execute(p);
    status = result.status;
    if (result.accepted) {
      const auto repaired_key = result.plan.repaired_landmark_key;
      tags_[repaired_key] = p.landmark_id;
      active_tag_keys_[p.landmark_id] = repaired_key;
      active_epochs_[p.landmark_id] = result.plan.creates_epoch ? p.proposed_epoch : 0U;
      health_reference_pose_[repaired_key] = backend_.estimate().at<gtsam::Pose3>(repaired_key);
      health_reference_observation_count_[repaired_key] =
          static_cast<std::size_t>(health_reference_warmup_observations_);
    }
    publish_map_odometry(p.timestamp);
  }
  void publish_map_odometry(const builtin_interfaces::msg::Time& stamp) {
    const auto snapshot = backend_.snapshot();
    const auto key = GtsamBackend::pose_key(graph_updates_.pose_index());
    if (!snapshot.values.exists(key)) return;
    const auto pose = snapshot.values.at<gtsam::Pose2>(key);
    nav_msgs::msg::Odometry message;
    message.header.stamp = stamp;
    message.header.frame_id = "map";
    message.child_frame_id = "base_footprint";
    message.pose.pose.position.x = pose.x();
    message.pose.pose.position.y = pose.y();
    message.pose.pose.orientation.z = std::sin(pose.theta() / 2.);
    message.pose.pose.orientation.w = std::cos(pose.theta() / 2.);
    map_odom_pub_->publish(message);
  }
  void publish() {
    // One snapshot keeps values, factors, IDs, and map version mutually consistent.
    auto snap = backend_.snapshot();
    const auto& values = snap.values;
    publish_map_odometry(stamp_);
    const auto batch = diagnostics_.prepare(backend_, tags_, prefit_innovation_by_factor_,
                                            health_candidate_residual_threshold_);
    const auto& groups = batch.groups;

    // Publish only landmarks with new factors: health updates are events, not polling.
    for (const auto& [id, group] : groups) {
      // Diagnostics are evidence updates, not periodic snapshots. Republishing
      // an unchanged landmark group when another tag triggers optimization
      // manufactures health decisions without a current observation.
      const std::size_t previous_group_size = diagnostics_.published_size(id);
      if (previous_group_size == group.size()) continue;
      robot_interfaces::msg::GraphDiagnostic message;
      message.schema_version = 4;
      message.run_id = run_id_;
      message.landmark_id = id;
      message.snapshot_id = snap.id;
      message.map_version = snap.map_version;
      const auto landmark_key =
          active_tag_keys_.count(id) ? active_tag_keys_.at(id) : GtsamBackend::landmark_key(id);
      message.current_landmark_pose = to_message(values.at<gtsam::Pose3>(landmark_key));
      message.reference_landmark_pose = message.current_landmark_pose;
      if (health_reference_pose_.count(landmark_key))
        message.reference_landmark_pose = to_message(health_reference_pose_.at(landmark_key));

      // Each high-residual view independently votes for a possible new tag pose.
      std::vector<gtsam::Pose3> candidate_poses;
      std::vector<gtsam::Pose3> anchor_only_candidate_poses;
      std::unordered_set<std::uint64_t> distinct_viewpoints;
      std::vector<std::pair<std::uint64_t, gtsam::Pose2>> distinct_viewpoint_poses;
      std::unordered_map<std::int64_t, std::uint64_t> candidate_viewpoint_by_timestamp;
      for (std::size_t group_index = 0; group_index < group.size(); ++group_index) {
        const auto& diagnostic = group[group_index];
        message.factor_ids.push_back(diagnostic.factor_index);
        // The optimized graph residual is coupled through robot poses and is
        // therefore unsuitable as target-local moved evidence. The prefit
        // innovation is measured against the immutable landmark-epoch
        // reference and remains attributable to this landmark observation.
        const double evidence_innovation =
            prefit_innovation_by_factor_.count(diagnostic.factor_index)
                ? prefit_innovation_by_factor_.at(diagnostic.factor_index)
                : 0.;
        // Health is a sequential update. Replaying the maximum residual from
        // the entire landmark history makes one transient outlier permanent.
        // Only factors added since this landmark's prior diagnostic contribute
        // current evidence; the complete history remains below for epoch and
        // repair-candidate construction.
        if (group_index >= previous_group_size)
          message.innovation_mahalanobis =
              std::max(message.innovation_mahalanobis, evidence_innovation);
        auto factor = std::dynamic_pointer_cast<TagObservationFactor>(
            backend_.graph().at(diagnostic.factor_index));
        auto switchable = std::dynamic_pointer_cast<SwitchableTagObservationFactor>(
            backend_.graph().at(diagnostic.factor_index));
        if (!factor && !switchable) continue;
        const auto robot_key = factor ? factor->key1() : switchable->key1();
        const auto pose_index = gtsam::Symbol(robot_key).index();
        const ObservationFactorRecord* observation_record = nullptr;
        for (const auto& record : backend_.observation_records()) {
          if (record.factor_index != diagnostic.factor_index) continue;
          observation_record = &record;
          message.observation_ids.push_back(record.observation_id);
          message.observation_robot_pose_indices.push_back(pose_index);
          break;
        }
        if (evidence_innovation <= health_candidate_residual_threshold_) continue;
        const auto robot = values.at<gtsam::Pose2>(robot_key);
        const gtsam::Pose3 map_base(gtsam::Rot3::Rz(robot.theta()),
                                    gtsam::Point3(robot.x(), robot.y(), 0));
        const auto candidate =
            map_base.compose(factor ? factor->base_camera() : switchable->base_camera())
                .compose(factor ? factor->measurement() : switchable->measurement());
        if (health_reference_pose_.count(landmark_key)) {
          const auto change = health_reference_pose_.at(landmark_key).between(candidate);
          if (change.translation().norm() < health_candidate_minimum_translation_ &&
              gtsam::Rot3::Logmap(change.rotation()).norm() < health_candidate_minimum_rotation_)
            continue;
        }
        candidate_poses.push_back(candidate);
        message.candidate_landmark_pose = to_message(candidate);
        // Reconstruct the target through frozen references of co-timestamped
        // *other* landmarks. This leave-one-landmark-out candidate never uses
        // the target-contaminated optimized robot pose. A real target move is
        // therefore local, while odometry corruption shared by all landmarks
        // cancels when a healthy visual anchor reconstructs the robot pose.
        if (observation_record) {
          for (const auto& [other_id, other_group] : groups) {
            if (other_id == id) continue;
            const auto other_key = active_tag_keys_.count(other_id)
                                       ? active_tag_keys_.at(other_id)
                                       : GtsamBackend::landmark_key(other_id);
            const auto reference = health_reference_pose_.find(other_key);
            if (reference == health_reference_pose_.end()) continue;
            for (const auto& other_diagnostic : other_group) {
              const ObservationFactorRecord* other_record = nullptr;
              for (const auto& record : backend_.observation_records()) {
                if (record.factor_index == other_diagnostic.factor_index) {
                  other_record = &record;
                  break;
                }
              }
              if (!other_record ||
                  other_record->timestamp_nanoseconds != observation_record->timestamp_nanoseconds)
                continue;
              const auto other_factor = std::dynamic_pointer_cast<TagObservationFactor>(
                  backend_.graph().at(other_diagnostic.factor_index));
              const auto other_switchable =
                  std::dynamic_pointer_cast<SwitchableTagObservationFactor>(
                      backend_.graph().at(other_diagnostic.factor_index));
              if (!other_factor && !other_switchable) continue;
              const auto& other_measurement =
                  other_factor ? other_factor->measurement() : other_switchable->measurement();
              const auto& other_base_camera =
                  other_factor ? other_factor->base_camera() : other_switchable->base_camera();
              const auto anchor_map_base = reference->second.compose(other_measurement.inverse())
                                               .compose(other_base_camera.inverse());
              anchor_only_candidate_poses.push_back(
                  anchor_map_base
                      .compose(factor ? factor->base_camera() : switchable->base_camera())
                      .compose(factor ? factor->measurement() : switchable->measurement()));
            }
          }
        }
        const auto robot_pose = values.at<gtsam::Pose2>(robot_key);
        bool geometrically_distinct = true;
        for (const auto& [selected_index, selected_pose] : distinct_viewpoint_poses) {
          (void)selected_index;
          const auto delta = selected_pose.between(robot_pose);
          if (std::hypot(delta.x(), delta.y()) < health_minimum_viewpoint_translation_ &&
              std::abs(delta.theta()) < health_minimum_viewpoint_rotation_) {
            geometrically_distinct = false;
            break;
          }
        }
        if (geometrically_distinct) {
          distinct_viewpoints.insert(pose_index);
          distinct_viewpoint_poses.emplace_back(pose_index, robot_pose);
        }
        if (observation_record) {
          message.candidate_observation_ids.push_back(observation_record->observation_id);
          if (geometrically_distinct)
            candidate_viewpoint_by_timestamp.emplace(observation_record->timestamp_nanoseconds,
                                                     pose_index);
        }
      }
      if (!anchor_only_candidate_poses.empty())
        candidate_poses = std::move(anchor_only_candidate_poses);
      message.robot_pose_indices.assign(distinct_viewpoints.begin(), distinct_viewpoints.end());
      message.independent_viewpoint_count = distinct_viewpoints.size();
      if (candidate_poses.size() >= 2) {
        const auto mean_pose = RepairScoring::robust_pose_mean(candidate_poses);
        message.candidate_landmark_pose = to_message(mean_pose);
        double squared_dispersion = 0.;
        for (const auto& pose : candidate_poses)
          squared_dispersion += gtsam::Pose3::Logmap(mean_pose.between(pose)).squaredNorm();
        message.candidate_pose_dispersion =
            std::sqrt(squared_dispersion / static_cast<double>(candidate_poses.size()));
      }
      if (!candidate_poses.empty() && health_reference_pose_.count(landmark_key)) {
        std::vector<double> translations, rotations;
        translations.reserve(candidate_poses.size());
        rotations.reserve(candidate_poses.size());
        for (const auto& candidate : candidate_poses) {
          const auto change = health_reference_pose_.at(landmark_key).between(candidate);
          translations.push_back(change.translation().norm());
          rotations.push_back(gtsam::Rot3::Logmap(change.rotation()).norm());
        }
        const auto median = [](std::vector<double>& values) {
          const auto middle = values.begin() + values.size() / 2;
          std::nth_element(values.begin(), middle, values.end());
          if (values.size() % 2) return *middle;
          const auto lower = *std::max_element(values.begin(), middle);
          return (lower + *middle) / 2.;
        };
        message.candidate_reference_translation = median(translations);
        message.candidate_reference_rotation = median(rotations);
      }
      std::unordered_set<int> anchors;
      std::unordered_set<int> neighbor_landmarks, inconsistent_neighbor_landmarks;
      std::size_t neighbor_observations = 0, inconsistent_neighbor_observations = 0;
      for (const auto& [other_id, other_group] : groups) {
        if (other_id == id) continue;
        bool observed_at_target_viewpoint = false;
        bool landmark_inconsistent = false;
        std::vector<std::uint64_t> consistent_pose_indices;
        std::vector<std::uint64_t> observed_target_pose_indices;
        for (const auto& diagnostic : other_group) {
          auto factor = std::dynamic_pointer_cast<TagObservationFactor>(
              backend_.graph().at(diagnostic.factor_index));
          auto switchable = std::dynamic_pointer_cast<SwitchableTagObservationFactor>(
              backend_.graph().at(diagnostic.factor_index));
          if (!factor && !switchable) continue;
          const ObservationFactorRecord* observation_record = nullptr;
          for (const auto& record : backend_.observation_records()) {
            if (record.factor_index != diagnostic.factor_index) continue;
            observation_record = &record;
            break;
          }
          if (!observation_record) continue;
          const auto target_viewpoint =
              candidate_viewpoint_by_timestamp.find(observation_record->timestamp_nanoseconds);
          if (target_viewpoint == candidate_viewpoint_by_timestamp.end()) continue;
          observed_at_target_viewpoint = true;
          observed_target_pose_indices.push_back(target_viewpoint->second);
          ++neighbor_observations;
          // Anchor health must use the same epoch-local evidence as landmark
          // classification. A graph residual is coupled through the shared
          // robot pose, so the moved target can otherwise disqualify healthy
          // neighboring anchors.
          const double neighbor_innovation =
              prefit_innovation_by_factor_.count(diagnostic.factor_index)
                  ? prefit_innovation_by_factor_.at(diagnostic.factor_index)
                  : 0.;
          if (neighbor_innovation > health_candidate_residual_threshold_) {
            ++inconsistent_neighbor_observations;
            landmark_inconsistent = true;
            continue;
          }
          // Report the target viewpoint supported by this co-timestamped
          // anchor. Anchor callbacks can receive a neighboring odometry index
          // even though they came from the same camera image.
          consistent_pose_indices.push_back(target_viewpoint->second);
        }
        if (!observed_at_target_viewpoint) continue;
        neighbor_landmarks.insert(other_id);
        if (landmark_inconsistent) {
          inconsistent_neighbor_landmarks.insert(other_id);
          // Residuals are coupled through shared optimized robot poses. Keep
          // this as a candidate anchor; the estimator still requires its
          // posterior to be HEALTHY before a proposal can use it.
          anchors.insert(other_id);
          for (const auto pose_index : observed_target_pose_indices) {
            message.anchor_observation_landmark_ids.push_back(other_id);
            message.anchor_observation_pose_indices.push_back(pose_index);
          }
          continue;
        }
        anchors.insert(other_id);
        for (const auto pose_index : consistent_pose_indices) {
          message.anchor_observation_landmark_ids.push_back(other_id);
          message.anchor_observation_pose_indices.push_back(pose_index);
        }
      }
      message.neighbor_inconsistency_fraction =
          neighbor_observations
              ? static_cast<double>(inconsistent_neighbor_observations) / neighbor_observations
              : 0.;
      message.distinct_neighbor_count = neighbor_landmarks.size();
      message.inconsistent_neighbor_landmark_count = inconsistent_neighbor_landmarks.size();
      // Robot-fault evidence must come from independently inconsistent,
      // co-visible landmarks.  A target-local landmark displacement can move
      // the optimized robot pose as a side effect; treating that pose
      // correction as if every observed neighbour were inconsistent converts
      // the moved landmark into a synthetic shared robot fault and suppresses
      // repair.  The counts above use immutable epoch-local prefit innovation
      // at the target observation timestamps, so retain them without a
      // pose-correction-based override.
      for (const auto anchor_id : anchors) {
        const auto anchor_key = active_tag_keys_.count(anchor_id)
                                    ? active_tag_keys_.at(anchor_id)
                                    : GtsamBackend::landmark_key(anchor_id);
        const auto reference = health_reference_pose_.find(anchor_key);
        if (reference == health_reference_pose_.end()) continue;
        message.covisible_landmark_ids.push_back(anchor_id);
        message.covisible_landmark_reference_poses.push_back(to_message(reference->second));
      }
      try {
        const auto covariance = backend_.marginal_covariance(landmark_key);
        if (covariance.rows() == 6 && covariance.cols() == 6 && covariance.allFinite()) {
          message.marginal_valid = true;
          for (std::size_t row = 0; row < 6; ++row)
            for (std::size_t column = 0; column < 6; ++column)
              message.landmark_covariance[row * 6 + column] = covariance(row, column);
        }
      } catch (const std::exception&) {
        message.marginal_valid = false;
      }
      message.timestamp = stamp_;
      diagnostic_pub_->publish(message);
      diagnostics_.mark_published(id, group.size());
    }
  }
  GtsamBackend backend_;
  RepairPlanner planner_;
  gtsam::Pose3 base_camera_;
  GraphUpdateCoordinator graph_updates_;
  int optimize_every_{5}, since_{0};
  int health_reference_warmup_observations_{6};
  std::string robust_model_, run_id_;
  bool mutation_enabled_{false};
  double robust_scale_{1.};
  double health_candidate_residual_threshold_{3.};
  double health_reference_update_gain_{0.1};
  double health_candidate_minimum_translation_{0.035};
  double health_candidate_minimum_rotation_{0.045};
  double health_minimum_viewpoint_translation_{0.0}, health_minimum_viewpoint_rotation_{0.0};
  double minimum_viewpoint_translation_{0.03}, minimum_viewpoint_rotation_{0.02};
  builtin_interfaces::msg::Time stamp_;
  std::unordered_map<gtsam::Key, int> tags_;
  std::unordered_map<int, gtsam::Key> active_tag_keys_;
  std::unordered_map<int, std::uint32_t> active_epochs_;
  DiagnosticCoordinator diagnostics_;
  std::unordered_map<std::size_t, double> prefit_innovation_by_factor_;
  std::unordered_map<gtsam::Key, gtsam::Pose3> health_reference_pose_;
  std::unordered_map<gtsam::Key, std::size_t> health_reference_observation_count_;
  rclcpp::Publisher<robot_interfaces::msg::GraphDiagnostic>::SharedPtr diagnostic_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr map_odom_pub_;
  rclcpp::Publisher<robot_interfaces::msg::VisibilityExpectation>::SharedPtr visibility_pub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_;
  rclcpp::Subscription<robot_interfaces::msg::LandmarkObservation>::SharedPtr obs_;
  rclcpp::Service<robot_interfaces::srv::CommitRepair>::SharedPtr repair_;
};
}  // namespace robot_mapping
int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<robot_mapping::SlamBackendNode>());
  rclcpp::shutdown();
  return 0;
}
