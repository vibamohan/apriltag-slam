#include <gtest/gtest.h>
/* Contract tests for conversions, custom factors, graph mechanics, snapshots,
 * robust baselines, epoch strategies, localized planning, held-out selection,
 * transaction rejection/rollback, and the independently validated commit path. */
#include <gtsam/geometry/Rot3.h>
#include <gtsam/inference/Symbol.h>

#include <array>
#include <stdexcept>

#include "robot_mapping/diagnostic_coordinator.hpp"
#include "robot_mapping/graph_update_coordinator.hpp"
#include "robot_mapping/gtsam_backend.hpp"
#include "robot_mapping/pose_conversions.hpp"
#include "robot_mapping/repair_coordinator.hpp"
#include "robot_mapping/repair_observation_selection.hpp"
#include "robot_mapping/repair_planner.hpp"
#include "robot_mapping/repair_scoring.hpp"
#include "robot_mapping/repair_transaction.hpp"
#include "robot_mapping/tag_corner_factor.hpp"
#include "robot_mapping/tag_observation_factor.hpp"

namespace {

gtsam::Pose3 map_base(const gtsam::Pose2& pose) {
  return gtsam::Pose3(gtsam::Rot3::Rz(pose.theta()), gtsam::Point3(pose.x(), pose.y(), 0.0));
}

TEST(PoseConversions, PreservePose3TranslationAndRotation) {
  const gtsam::Pose3 original(gtsam::Rot3::RzRyRx(.3, -.2, .1), gtsam::Point3(1., 2., 3.));
  const auto converted = robot_mapping::to_pose3(robot_mapping::to_message(original));
  EXPECT_LT(gtsam::Pose3::Logmap(original.between(converted)).norm(), 1e-12);
}

TEST(PoseConversions, ExtractPlanarYaw) {
  geometry_msgs::msg::Pose message;
  message.position.x = 1.;
  message.position.y = -2.;
  const auto quaternion = gtsam::Rot3::Rz(.4).toQuaternion();
  message.orientation.w = quaternion.w();
  message.orientation.z = quaternion.z();
  const auto pose = robot_mapping::to_pose2(message);
  EXPECT_NEAR(pose.x(), 1., 1e-12);
  EXPECT_NEAR(pose.y(), -2., 1e-12);
  EXPECT_NEAR(pose.theta(), .4, 1e-12);
}

TEST(GraphUpdateCoordinator, AddsPriorThenRelativeOdometry) {
  robot_mapping::GtsamBackend backend;
  robot_mapping::GraphUpdateCoordinator updates;
  updates.add_odometry(backend, gtsam::Pose2(1., 2., .1));
  updates.add_odometry(backend, gtsam::Pose2(1.5, 2., .2));
  EXPECT_TRUE(updates.initialized());
  EXPECT_EQ(updates.pose_index(), 1U);
  EXPECT_EQ(backend.graph().size(), 2U);
  EXPECT_TRUE(backend.contains(robot_mapping::GtsamBackend::pose_key(1)));
  EXPECT_NEAR(updates.map_base_pose().x(), 1.5, 1e-12);
}

TEST(DiagnosticCoordinator, TracksPublicationProgress) {
  robot_mapping::DiagnosticCoordinator diagnostics;
  EXPECT_EQ(diagnostics.published_size(4), 0U);
  diagnostics.mark_published(4, 7);
  EXPECT_EQ(diagnostics.published_size(4), 7U);
}

TEST(RepairScoring, FailsClosedWithoutHeldOutObservations) {
  robot_mapping::GtsamBackend backend;
  backend.add_pose_prior(0, gtsam::Pose2(), {.01, .01, .01});
  backend.add_landmark_initial(2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1., 0., 1.)));
  robot_mapping::RepairPlanRequest request;
  request.landmark_id = 2;
  const auto snapshot = backend.snapshot();
  const auto score = robot_mapping::RepairScoring::held_out(
      snapshot, request, {}, robot_mapping::GtsamBackend::landmark_key(2), 1.5);
  EXPECT_EQ(score.count, 0U);
  EXPECT_TRUE(std::isinf(score.objective));
  EXPECT_DOUBLE_EQ(robot_mapping::RepairScoring::boundary_error_increase(snapshot, snapshot, {}),
                   0.);
}

TEST(RepairScoring, RobustPoseMeanRejectsMirroredRotationBasin) {
  const std::vector<gtsam::Pose3> candidates{
      gtsam::Pose3(gtsam::Rot3::Rz(1.04), gtsam::Point3(2.0, 0.0, 1.0)),
      gtsam::Pose3(gtsam::Rot3::Rz(1.05), gtsam::Point3(2.01, 0.0, 1.0)),
      gtsam::Pose3(gtsam::Rot3::Rz(1.03), gtsam::Point3(1.99, 0.0, 1.0)),
      gtsam::Pose3(gtsam::Rot3::Rz(-1.05), gtsam::Point3(2.0, 0.0, 1.0))};

  const auto result = robot_mapping::RepairScoring::robust_pose_mean(candidates);
  EXPECT_NEAR(result.x(), 2.0, 1e-9);
  EXPECT_NEAR(result.rotation().yaw(), 1.04, 1e-9);
}

TEST(RepairCoordinator, RejectsMutationWhenRunningInShadowMode) {
  robot_mapping::GtsamBackend backend;
  robot_mapping::RepairPlanner planner;
  robot_interfaces::msg::RepairProposal proposal;
  proposal.landmark_id = 2;
  const auto result = robot_mapping::RepairCoordinator(backend, planner, false).execute(proposal);
  EXPECT_FALSE(result.accepted);
  EXPECT_EQ(result.status.state, robot_interfaces::msg::RepairStatus::REJECTED);
  EXPECT_EQ(result.status.detail, "graph mutation disabled (shadow mode)");
  EXPECT_TRUE(result.status.rollback_verified);
}

TEST(TagCornerFactor, HasZeroErrorForConsistentFourCornerProjection) {
  const std::array<double, 8> corners{315., 245., 325., 245., 325., 235., 315., 235.};
  const std::array<double, 9> intrinsics{100., 0., 320., 0., 100., 240., 0., 0., 1.};
  robot_mapping::TagCornerFactor factor(gtsam::Symbol('x', 0), gtsam::Symbol('l', 1),
                                        gtsam::Symbol('c', 0), gtsam::Pose3(), corners, intrinsics,
                                        {}, .2, gtsam::noiseModel::Isotropic::Sigma(8, 1.));
  const auto error =
      factor.evaluateError(gtsam::Pose2(), gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0., 0., 2.)),
                           gtsam::Pose3(), {}, {}, {});
  EXPECT_LT(error.norm(), 1e-9);
}

TEST(TagCornerFactor, FailsClosedForPointBehindCamera) {
  const std::array<double, 8> corners{};
  const std::array<double, 9> intrinsics{100., 0., 320., 0., 100., 240., 0., 0., 1.};
  robot_mapping::TagCornerFactor factor(gtsam::Symbol('x', 0), gtsam::Symbol('l', 1),
                                        gtsam::Symbol('c', 0), gtsam::Pose3(), corners, intrinsics,
                                        {}, .2, gtsam::noiseModel::Isotropic::Sigma(8, 1.));
  const auto error =
      factor.evaluateError(gtsam::Pose2(), gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0., 0., -2.)),
                           gtsam::Pose3(), {}, {}, {});
  EXPECT_TRUE(error.allFinite());
  EXPECT_GT(error.norm(), 1e5);
}

}  // namespace

TEST(TagObservationFactor, UsesFrozenResidualConventionAndValidJacobians) {
  const gtsam::Pose2 robot(1.0, -0.5, 0.3);
  const gtsam::Pose3 base_camera(gtsam::Rot3::RzRyRx(-1.5708, 0.0, -1.5708),
                                 gtsam::Point3(0.2, 0.0, 0.6));
  const gtsam::Pose3 landmark(gtsam::Rot3::RzRyRx(1.5708, 0.0, -0.4), gtsam::Point3(2.5, 1.2, 1.0));
  const gtsam::Pose3 measured = map_base(robot).compose(base_camera).between(landmark);
  const auto noise = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector6::Ones());
  robot_mapping::TagObservationFactor factor(1, 2, measured, base_camera, noise);

  gtsam::Matrix H_robot;
  gtsam::Matrix H_landmark;
  const auto exact_error = factor.evaluateError(robot, landmark, &H_robot, &H_landmark);
  EXPECT_LT(exact_error.norm(), 1e-9);
  EXPECT_EQ(H_robot.rows(), 6);
  EXPECT_EQ(H_robot.cols(), 3);
  EXPECT_EQ(H_landmark.rows(), 6);
  EXPECT_EQ(H_landmark.cols(), 6);

  const auto displaced =
      landmark.compose(gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0.1, 0.0, 0.0)));
  const auto displaced_error = factor.evaluateError(robot, displaced, nullptr, nullptr);
  EXPECT_GT(displaced_error.head<3>().norm(), 0.05);
  EXPECT_LT(displaced_error.tail<3>().norm(), 1e-6);
}

TEST(GtsamBackend, OptimizesBasicPoseGraphAndStoresLandmark) {
  robot_mapping::GtsamBackend backend;
  backend.add_pose_prior(0, gtsam::Pose2(0.0, 0.0, 0.0), {0.01, 0.01, 0.01});
  backend.add_odometry(0, 1, gtsam::Pose2(1.0, 0.0, 0.0), gtsam::Pose2(1.2, 0.1, 0.05),
                       {0.05, 0.05, 0.02});
  backend.add_landmark_prior(7, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(2.0, 1.0, 0.5)),
                             {0.01, 0.01, 0.01, 0.02, 0.02, 0.02});

  const auto summary = backend.optimize();
  EXPECT_EQ(summary.factor_count, 3U);
  EXPECT_EQ(summary.value_count, 3U);
  EXPECT_LE(summary.final_error, summary.initial_error);

  const auto pose = backend.estimate().at<gtsam::Pose2>(backend.pose_key(1));
  EXPECT_NEAR(pose.x(), 1.0, 1e-6);
  EXPECT_NEAR(pose.y(), 0.0, 1e-6);
  EXPECT_TRUE(backend.contains(backend.landmark_key(7)));
}

TEST(GtsamBackend, RejectsInvalidGraphConstruction) {
  robot_mapping::GtsamBackend backend;
  EXPECT_THROW(backend.add_odometry(0, 1, gtsam::Pose2(), gtsam::Pose2(), {0.1, 0.1, 0.1}),
               std::invalid_argument);
  EXPECT_THROW(backend.add_pose_prior(0, gtsam::Pose2(), {0.0, 0.1, 0.1}), std::invalid_argument);
  EXPECT_THROW(backend.optimize(), std::logic_error);
}

TEST(GtsamBackend, OptimizesPlanarRobotToPose3TagObservation) {
  robot_mapping::GtsamBackend backend;
  const gtsam::Pose2 robot(0.4, -0.2, 0.15);
  const gtsam::Pose3 base_camera(gtsam::Rot3::RzRyRx(-1.5708, 0.0, -1.5708),
                                 gtsam::Point3(0.2, 0.0, 0.6));
  const gtsam::Pose3 truth(gtsam::Rot3::RzRyRx(1.5708, 0.0, -0.5), gtsam::Point3(2.0, 1.0, 0.9));
  const gtsam::Pose3 measurement = map_base(robot).compose(base_camera).between(truth);
  const gtsam::Pose3 initial =
      truth.compose(gtsam::Pose3(gtsam::Rot3::Rz(0.08), gtsam::Point3(0.2, -0.1, 0.05)));

  backend.add_pose_prior(0, robot, {1e-4, 1e-4, 1e-4});
  backend.add_landmark_initial(0, initial);
  backend.add_tag_observation(0, 0, measurement, base_camera, {0.02, 0.02, 0.02, 0.01, 0.01, 0.01});
  const auto summary = backend.optimize();

  EXPECT_LT(summary.final_error, summary.initial_error);
  const auto estimate = backend.estimate().at<gtsam::Pose3>(backend.landmark_key(0));
  EXPECT_LT(gtsam::Pose3::Logmap(truth.between(estimate)).norm(), 1e-5);
}

TEST(GtsamBackend, ReportsResidualsMarginalsAndImmutableSnapshots) {
  robot_mapping::GtsamBackend backend;
  backend.add_pose_prior(0, gtsam::Pose2(), {0.01, 0.01, 0.01});
  backend.add_landmark_initial(2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 0)));
  backend.add_tag_observation(0, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 0)),
                              gtsam::Pose3(), {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, "observation-1");
  backend.optimize();
  const auto snapshot = backend.snapshot();
  EXPECT_EQ(snapshot.map_version, 0U);
  EXPECT_FALSE(backend.factor_diagnostics().empty());
  EXPECT_EQ(backend.marginal_covariance(backend.landmark_key(2)).rows(), 6);
  EXPECT_EQ(snapshot.observations.at(0).observation_id, "observation-1");
}

TEST(GtsamBackend, SnapshotIncludesVariablesAddedAfterOptimization) {
  robot_mapping::GtsamBackend backend;
  backend.add_pose_prior(0, gtsam::Pose2(), {0.01, 0.01, 0.01});
  backend.add_landmark_initial(2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 0)));
  backend.add_tag_observation(0, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 0)),
                              gtsam::Pose3(), {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, "before");
  backend.optimize();

  backend.add_odometry(0, 1, gtsam::Pose2(0.1, 0, 0), gtsam::Pose2(0.1, 0, 0), {0.05, 0.05, 0.02});
  backend.add_tag_observation(1, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0.9, 0, 0)),
                              gtsam::Pose3(), {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, "after");

  const auto snapshot = backend.snapshot();
  EXPECT_TRUE(snapshot.values.exists(backend.pose_key(1)));
  EXPECT_NO_THROW(backend.create_epoch_candidate(
      snapshot, 2, 1, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1.2, 0, 0)), {"after"}));
}

TEST(GtsamBackend, CreatesNewEpochAndReassignsOnlySelectedObservations) {
  robot_mapping::GtsamBackend backend;
  backend.add_pose_prior(0, gtsam::Pose2(), {0.01, 0.01, 0.01});
  backend.add_landmark_initial(2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 0)));
  backend.add_tag_observation(0, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 0)),
                              gtsam::Pose3(), {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, "before");
  backend.add_tag_observation(0, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1.2, 0, 0)),
                              gtsam::Pose3(), {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, "after");
  const auto baseline = backend.snapshot();
  const auto candidate = backend.create_epoch_candidate(
      baseline, 2, 1, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1.2, 0, 0)), {"after"});
  EXPECT_TRUE(candidate.values.exists(backend.landmark_epoch_key(2, 1)));
  EXPECT_EQ(candidate.observations.at(0).epoch, 0U);
  EXPECT_EQ(candidate.observations.at(1).epoch, 1U);
}

TEST(GtsamBackend, OverwriteRetainsHistoryAndUsesOriginalLandmarkKey) {
  robot_mapping::GtsamBackend backend;
  backend.add_pose_prior(0, gtsam::Pose2(), {0.01, 0.01, 0.01});
  backend.add_landmark_initial(2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 0)));
  backend.add_tag_observation(0, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 0)),
                              gtsam::Pose3(), {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, "before");
  backend.add_tag_observation(0, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1.2, 0, 0)),
                              gtsam::Pose3(), {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, "after");
  const auto baseline = backend.snapshot();
  const auto candidate = backend.create_overwrite_candidate(
      baseline, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1.2, 0, 0)));

  EXPECT_EQ(candidate.graph.size(), baseline.graph.size());
  EXPECT_EQ(candidate.observations.size(), 2U);
  EXPECT_FALSE(candidate.values.exists(backend.landmark_epoch_key(2, 1)));
  EXPECT_NEAR(candidate.values.at<gtsam::Pose3>(backend.landmark_key(2)).x(), 1.2, 1e-12);
}

TEST(GtsamBackend, DiscardRemapRemovesHistoricalTargetFactors) {
  robot_mapping::GtsamBackend backend;
  backend.add_pose_prior(0, gtsam::Pose2(), {0.01, 0.01, 0.01});
  backend.add_landmark_initial(2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 0)));
  backend.add_tag_observation(0, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 0)),
                              gtsam::Pose3(), {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, "before");
  backend.add_tag_observation(0, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1.2, 0, 0)),
                              gtsam::Pose3(), {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, "after");
  const auto baseline = backend.snapshot();
  const auto before_factor = baseline.observations.at(0).factor_index;
  const auto after_factor = baseline.observations.at(1).factor_index;
  const auto candidate = backend.create_discard_remap_candidate(
      baseline, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1.2, 0, 0)), {"after"});

  EXPECT_EQ(candidate.observations.size(), 1U);
  EXPECT_EQ(candidate.observations.front().observation_id, "after");
  EXPECT_FALSE(candidate.graph.at(before_factor));
  EXPECT_TRUE(candidate.graph.at(after_factor));
  EXPECT_FALSE(candidate.values.exists(backend.landmark_epoch_key(2, 1)));
}

TEST(RepairPlanner, CreatesLocalizedCandidate) {
  robot_mapping::GtsamBackend backend;
  backend.add_pose_prior(0, gtsam::Pose2(), {0.01, 0.01, 0.01});
  backend.add_landmark_initial(2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 0)));
  backend.add_tag_observation(0, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 0)),
                              gtsam::Pose3(), {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, "before");
  backend.add_tag_observation(0, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1.2, 0, 0)),
                              gtsam::Pose3(), {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, "after");
  robot_mapping::RepairPlannerOptions planner_options;
  planner_options.maximum_local_factor_fraction = 1.0;
  robot_mapping::RepairPlanner planner(planner_options);
  robot_mapping::RepairPlanRequest request;
  request.landmark_id = 2;
  request.proposed_epoch = 1;
  request.proposed_pose = gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1.2, 0, 0));
  request.observation_ids = {"after"};

  const auto plan = planner.create(backend, request);

  EXPECT_TRUE(plan.candidate.values.exists(backend.landmark_epoch_key(2, 1)));
  EXPECT_TRUE(plan.adjustable_keys.count(backend.landmark_epoch_key(2, 1)));
  EXPECT_GT(plan.local_summary.factor_count, 0U);
}

TEST(RepairPlanner, HoldsOutThreeChronologicalIndependentViewpoints) {
  robot_mapping::GtsamBackend backend;
  backend.add_pose_prior(0, gtsam::Pose2(), {0.01, 0.01, 0.01});
  backend.add_landmark_initial(2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 1)));
  backend.add_tag_observation(0, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 1)),
                              gtsam::Pose3(), {.1, .1, .1, .1, .1, .1}, "historical");
  std::vector<std::string> observation_ids;
  std::vector<std::uint64_t> pose_indices;
  for (std::uint64_t index = 0; index < 15; ++index) {
    if (index > 0)
      backend.add_odometry(index - 1, index, gtsam::Pose2(.01, 0, 0),
                           gtsam::Pose2(.01 * index, 0, 0), {.05, .05, .02});
    const auto id = "observation-" + std::to_string(index);
    observation_ids.push_back(id);
    pose_indices.push_back(index);
    backend.add_tag_observation(
        index, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1. - .01 * index, 0, 1)),
        gtsam::Pose3(), {.1, .1, .1, .1, .1, .1}, id, 0, "least_squares", 1., {}, {}, {}, 0.,
        static_cast<std::int64_t>((index + 1) * 1000000000ULL));
  }
  robot_mapping::RepairPlanRequest request;
  request.landmark_id = 2;
  request.proposed_epoch = 1;
  request.proposed_pose = gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1.2, 0, 1));
  request.observation_ids = observation_ids;
  request.adjustable_robot_pose_indices = pose_indices;

  const auto selection =
      robot_mapping::select_repair_observations(backend.snapshot(), request, 3, .03, .02);
  EXPECT_EQ(selection.held_out_ids.size(), 3U);
  EXPECT_EQ(selection.held_out_viewpoints.size(), 3U);
  EXPECT_EQ(selection.fit_request.observation_ids.size(), observation_ids.size() - 3);

  robot_mapping::RepairPlannerOptions planner_options;
  planner_options.maximum_local_factor_fraction = 1.0;
  const auto plan = robot_mapping::RepairPlanner(planner_options).create(backend, request);

  EXPECT_EQ(plan.held_out_observation_count, 3U);
  EXPECT_FALSE(plan.held_out_validation_passed);
  EXPECT_GE(plan.local_summary.duration_seconds, 0.);
  EXPECT_GE(plan.global_summary.duration_seconds, 0.);
}

TEST(RepairPlanner, KeepsCornerHypothesisFixedDuringEpochNeighborhoodRefinement) {
  robot_mapping::GtsamBackend backend;
  backend.add_pose_prior(0, gtsam::Pose2(), {0.01, 0.01, 0.01});
  backend.add_landmark_initial(2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 1)));
  backend.add_tag_observation(0, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 1)),
                              gtsam::Pose3(), {.1, .1, .1, .1, .1, .1},
                              "fixed-epoch-historical");
  std::vector<std::string> observation_ids;
  std::vector<std::uint64_t> pose_indices;
  for (std::uint64_t index = 0; index < 8; ++index) {
    if (index > 0)
      backend.add_odometry(index - 1, index, gtsam::Pose2(.05, 0, 0),
                           gtsam::Pose2(.05 * index, 0, 0), {.05, .05, .02});
    const auto id = "fixed-epoch-observation-" + std::to_string(index);
    observation_ids.push_back(id);
    pose_indices.push_back(index);
    backend.add_tag_observation(
        index, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1. - .05 * index, 0, 1)),
        gtsam::Pose3(), {.1, .1, .1, .1, .1, .1}, id, 0, "least_squares", 1., {}, {}, {}, 0.,
        static_cast<std::int64_t>((index + 1) * 1000000000ULL));
  }
  robot_mapping::RepairPlanRequest request;
  request.landmark_id = 2;
  request.proposed_epoch = 1;
  request.proposed_pose = gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1.2, 0, 1));
  request.reference_pose = request.proposed_pose;
  request.observation_ids = observation_ids;
  request.adjustable_robot_pose_indices = pose_indices;
  robot_mapping::RepairPlannerOptions options;
  options.maximum_local_factor_fraction = 1.0;

  const auto plan = robot_mapping::RepairPlanner(options).create(backend, request);
  const auto epoch_key = robot_mapping::GtsamBackend::landmark_epoch_key(2, 1);
  const auto refinement_delta = gtsam::Pose3::Logmap(
      plan.optimized_landmark_pose.between(plan.candidate.values.at<gtsam::Pose3>(epoch_key)));

  EXPECT_LT(refinement_delta.norm(), 1e-5);
  EXPECT_GT(plan.local_summary.factor_count, 0U);
}

TEST(RepairPlanner, RegionPoliciesSelectDeclaredPoseSets) {
  const auto create_plan = [](const std::string& policy) {
    robot_mapping::GtsamBackend backend;
    backend.add_pose_prior(0, gtsam::Pose2(), {0.01, 0.01, 0.01});
    backend.add_landmark_initial(2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 1)));
    backend.add_tag_observation(0, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 1)),
                                gtsam::Pose3(), {.1, .1, .1, .1, .1, .1}, "policy-historical");
    std::vector<std::string> observation_ids;
    for (std::uint64_t index = 0; index < 10; ++index) {
      if (index > 0)
        backend.add_odometry(index - 1, index, gtsam::Pose2(.05, 0, 0),
                             gtsam::Pose2(.05 * index, 0, 0), {.05, .05, .02});
      const auto id = "policy-observation-" + std::to_string(index);
      observation_ids.push_back(id);
      backend.add_tag_observation(
          index, 2, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1. - .05 * index, 0, 1)),
          gtsam::Pose3(), {.1, .1, .1, .1, .1, .1}, id, 0, "least_squares", 1., {}, {}, {}, 0.,
          static_cast<std::int64_t>((index + 1) * 1000000000ULL));
    }
    robot_mapping::RepairPlanRequest request;
    request.landmark_id = 2;
    request.proposed_epoch = 1;
    request.proposed_pose = gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1.2, 0, 1));
    request.observation_ids = observation_ids;
    request.adjustable_robot_pose_indices = {4, 6};
    robot_mapping::RepairPlannerOptions options;
    options.maximum_local_factor_fraction = 1.0;
    options.region_policy = policy;
    return robot_mapping::RepairPlanner(options).create(backend, request);
  };

  const auto induced = create_plan("observation_induced");
  EXPECT_EQ(induced.region_policy, "observation_induced");
  EXPECT_TRUE(induced.adjustable_keys.count(robot_mapping::GtsamBackend::pose_key(4)));
  EXPECT_FALSE(induced.adjustable_keys.count(robot_mapping::GtsamBackend::pose_key(5)));
  EXPECT_TRUE(induced.adjustable_keys.count(robot_mapping::GtsamBackend::pose_key(6)));

  const auto temporal = create_plan("temporal_window");
  EXPECT_EQ(temporal.region_policy, "temporal_window");
  EXPECT_TRUE(temporal.adjustable_keys.count(robot_mapping::GtsamBackend::pose_key(5)));
  EXPECT_FALSE(temporal.adjustable_keys.count(robot_mapping::GtsamBackend::pose_key(3)));

  const auto connected = create_plan("connected_poses");
  EXPECT_EQ(connected.region_policy, "connected_poses");
  EXPECT_TRUE(connected.adjustable_keys.count(robot_mapping::GtsamBackend::pose_key(3)));
  EXPECT_TRUE(connected.adjustable_keys.count(robot_mapping::GtsamBackend::pose_key(7)));
}

TEST(CommitRepair, RejectsInsufficientAnchorsWithoutMutatingMap) {
  robot_mapping::GtsamBackend backend;
  backend.add_pose_prior(0, gtsam::Pose2(), {0.01, 0.01, 0.01});
  const auto baseline = backend.snapshot();
  auto candidate = baseline;
  robot_mapping::RepairEvidence evidence;
  evidence.anchor_count = 1;
  const auto result = robot_mapping::commit_repair(backend, baseline, candidate, evidence);
  EXPECT_FALSE(result.accepted);
  EXPECT_EQ(backend.map_version(), 0U);
}

TEST(CommitRepair, RejectsCandidateWithoutNewPoseEpoch) {
  robot_mapping::GtsamBackend backend;
  backend.add_pose_prior(0, gtsam::Pose2(), {0.01, 0.01, 0.01});
  const auto baseline = backend.snapshot();
  robot_mapping::RepairEvidence evidence;
  evidence.anchor_count = 2;
  evidence.anchor_supported_viewpoint_count = 3;
  evidence.movement_hypothesis_wins = true;
  const auto result = robot_mapping::commit_repair(backend, baseline, baseline, evidence);
  EXPECT_FALSE(result.accepted);
  EXPECT_EQ(result.reason, "candidate repair graph is invalid");
}

TEST(CommitRepair, RejectsWhenCameraReprojectionHypothesisWins) {
  robot_mapping::GtsamBackend backend;
  backend.add_pose_prior(0, gtsam::Pose2(), {0.01, 0.01, 0.01});
  const auto baseline = backend.snapshot();
  robot_mapping::RepairEvidence evidence;
  evidence.anchor_count = 2;
  evidence.anchor_supported_viewpoint_count = 3;
  const auto result = robot_mapping::commit_repair(backend, baseline, baseline, evidence);
  EXPECT_FALSE(result.accepted);
  EXPECT_EQ(result.reason,
            "camera hypothesis explains reprojection evidence as well as landmark movement");
}

TEST(CommitRepair, RejectsFailedHeldOutReprojectionValidation) {
  robot_mapping::GtsamBackend backend;
  backend.add_pose_prior(0, gtsam::Pose2(), {0.01, 0.01, 0.01});
  const auto baseline = backend.snapshot();
  robot_mapping::RepairEvidence evidence;
  evidence.anchor_count = 2;
  evidence.anchor_supported_viewpoint_count = 3;
  evidence.movement_hypothesis_wins = true;
  evidence.held_out_validation_passed = false;
  const auto result = robot_mapping::commit_repair(backend, baseline, baseline, evidence);
  EXPECT_FALSE(result.accepted);
  EXPECT_EQ(result.reason, "repair does not improve held-out corner reprojection error");
  EXPECT_EQ(backend.map_version(), 0U);
}

TEST(CommitRepair, AcceptsIndependentlyValidatedEpochWithoutCoupledGraphReduction) {
  robot_mapping::GtsamBackend backend;
  backend.add_pose_prior(0, gtsam::Pose2(), {0.01, 0.01, 0.01});
  const auto baseline = backend.snapshot();
  auto candidate = baseline;
  candidate.values.insert(robot_mapping::GtsamBackend::landmark_epoch_key(2, 1),
                          gtsam::Pose3(gtsam::Rot3::Rz(1.0471975512),
                                       gtsam::Point3(1., 0., 1.)));
  ASSERT_DOUBLE_EQ(candidate.graph.error(candidate.values),
                   baseline.graph.error(baseline.values));

  robot_mapping::RepairEvidence evidence;
  evidence.anchor_count = 2;
  evidence.anchor_supported_viewpoint_count = 3;
  evidence.movement_hypothesis_wins = true;
  evidence.covariance_valid = true;
  evidence.held_out_validation_passed = true;
  evidence.requires_epoch = true;
  evidence.rotation = 1.0471975512;

  const auto result = robot_mapping::commit_repair(backend, baseline, candidate, evidence);

  EXPECT_TRUE(result.accepted);
  EXPECT_EQ(result.reason, "repair committed");
  EXPECT_TRUE(result.rollback_verified);
  EXPECT_EQ(backend.map_version(), 1U);
  EXPECT_TRUE(backend.contains(robot_mapping::GtsamBackend::landmark_epoch_key(2, 1)));
}

TEST(GtsamBackend, RobustObservationBaselinesAreExecutable) {
  for (const std::string model : {"least_squares", "huber", "dcs", "switchable_constraints"}) {
    robot_mapping::GtsamBackend backend;
    backend.add_pose_prior(0, gtsam::Pose2(), {.01, .01, .01});
    backend.add_landmark_initial(1, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 0)));
    backend.add_tag_observation(0, 1, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1, 0, 0)),
                                gtsam::Pose3(), {.1, .1, .1, .1, .1, .1}, "observation", 0, model,
                                1.0);
    EXPECT_NO_THROW(backend.optimize());
  }
}
