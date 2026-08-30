#include "robot_mapping/repair_planner.hpp"

#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/PriorFactor.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "robot_mapping/repair_observation_selection.hpp"
#include "robot_mapping/repair_scoring.hpp"
#include "robot_mapping/switchable_tag_observation_factor.hpp"
#include "robot_mapping/tag_corner_factor.hpp"
#include "robot_mapping/tag_observation_factor.hpp"

/*
 * LINE-BY-LINE READING MAP
 * ------------------------
 * This file runs a controlled experiment for every proposed repair, entirely
 * on graph copies. The first helper reconstructs robot poses from healthy
 * anchors at the same timestamp. RepairScoring implements a robust pose
 * medoid/mean, competing movement-vs-camera hypotheses, independent held-out
 * corner error, and boundary damage.
 *
 * RepairPlanner::create snapshots the baseline; reserves independent views;
 * fits both causal hypotheses; creates a candidate; selects a bounded region;
 * solves a fair global oracle and localized candidate on identical training
 * evidence; compares repaired-epoch factors; scores held-out pixels; validates
 * covariance; and measures boundary/unaffected drift. It returns evidence but
 * never mutates the live graph.
 */

namespace robot_mapping {

namespace {

std::optional<gtsam::Pose2> anchor_conditioned_robot_pose(
    const GraphSnapshot& snapshot, const RepairPlanRequest& request,
    std::int64_t timestamp_nanoseconds) {
  const std::unordered_set<int> anchors(request.anchor_landmark_ids.begin(),
                                        request.anchor_landmark_ids.end());
  for (const auto& record : snapshot.observations) {
    if (!anchors.count(static_cast<int>(record.landmark_id)) ||
        record.timestamp_nanoseconds != timestamp_nanoseconds)
      continue;
    const auto anchor_it = std::find(request.anchor_landmark_ids.begin(),
                                     request.anchor_landmark_ids.end(),
                                     static_cast<int>(record.landmark_id));
    const auto anchor_index = std::distance(request.anchor_landmark_ids.begin(), anchor_it);
    if (anchor_it == request.anchor_landmark_ids.end() ||
        anchor_index >= static_cast<std::ptrdiff_t>(
                            request.anchor_landmark_reference_poses.size()) ||
        record.factor_index >= snapshot.graph.size())
      continue;
    const auto factor =
        std::dynamic_pointer_cast<TagObservationFactor>(snapshot.graph.at(record.factor_index));
    const auto switchable = std::dynamic_pointer_cast<SwitchableTagObservationFactor>(
        snapshot.graph.at(record.factor_index));
    if (!factor && !switchable) continue;
    const auto& measurement = factor ? factor->measurement() : switchable->measurement();
    const auto& base_camera = factor ? factor->base_camera() : switchable->base_camera();
    const auto map_base = request.anchor_landmark_reference_poses[anchor_index]
                              .compose(measurement.inverse())
                              .compose(base_camera.inverse());
    const auto rotation = map_base.rotation().matrix();
    return gtsam::Pose2(map_base.x(), map_base.y(),
                        std::atan2(rotation(1, 0), rotation(0, 0)));
  }
  return std::nullopt;
}

}  // namespace

gtsam::Pose3 RepairScoring::robust_pose_mean(const std::vector<gtsam::Pose3>& poses) {
  // Start from an SE(3) medoid so one mirrored planar-tag solution cannot dominate.
  if (poses.empty()) throw std::invalid_argument("cannot average an empty pose set");
  if (poses.size() == 1) return poses.front();

  // Anchor-only planar-tag reconstructions occasionally contain a mirrored
  // rotational basin. A tangent mean around the first sample lets that basin
  // bias every repair candidate. Center on the geodesic medoid, then trim
  // samples outside the local consensus before taking the tangent mean.
  std::size_t medoid_index = 0;
  double best_total_distance = std::numeric_limits<double>::infinity();
  for (std::size_t candidate = 0; candidate < poses.size(); ++candidate) {
    double total_distance = 0.;
    for (const auto& pose : poses)
      total_distance += gtsam::Pose3::Logmap(poses[candidate].between(pose)).norm();
    if (total_distance < best_total_distance) {
      best_total_distance = total_distance;
      medoid_index = candidate;
    }
  }

  const auto& medoid = poses[medoid_index];
  std::vector<double> distances;
  distances.reserve(poses.size());
  for (const auto& pose : poses)
    distances.push_back(gtsam::Pose3::Logmap(medoid.between(pose)).norm());
  auto ordered_distances = distances;
  const auto middle = ordered_distances.begin() + ordered_distances.size() / 2;
  std::nth_element(ordered_distances.begin(), middle, ordered_distances.end());
  const double median_distance = *middle;
  const double consensus_radius = std::max(0.05, 2.5 * median_distance);

  gtsam::Vector6 mean_delta = gtsam::Vector6::Zero();
  std::size_t consensus_count = 0;
  for (std::size_t index = 0; index < poses.size(); ++index) {
    if (distances[index] > consensus_radius) continue;
    mean_delta += gtsam::Pose3::Logmap(medoid.between(poses[index]));
    ++consensus_count;
  }
  if (!consensus_count) return medoid;
  mean_delta /= static_cast<double>(consensus_count);
  return medoid.compose(gtsam::Pose3::Expmap(mean_delta));
}

double RepairScoring::hypothesis(const GraphSnapshot& snapshot, const RepairPlanRequest& request,
                                 bool camera_hypothesis, double corner_sigma_pixels,
                                 double robot_pose_sigma, gtsam::Pose3* optimized_landmark) {
  const auto correction_key = gtsam::Symbol('c', 0);
  const auto epoch_key =
      GtsamBackend::landmark_epoch_key(request.landmark_id, request.proposed_epoch);
  std::unordered_set<std::string> selected(request.observation_ids.begin(),
                                           request.observation_ids.end());
  std::unordered_set<int> anchors(request.anchor_landmark_ids.begin(),
                                  request.anchor_landmark_ids.end());
  std::unordered_set<std::int64_t> target_timestamps;
  for (const auto& record : snapshot.observations)
    if (record.landmark_id == request.landmark_id && selected.count(record.observation_id))
      target_timestamps.insert(record.timestamp_nanoseconds);
  gtsam::NonlinearFactorGraph graph;
  gtsam::Values values;
  values.insert(correction_key, gtsam::Pose3());
  std::size_t reprojection_count = 0;
  for (const auto& record : snapshot.observations) {
    const bool target =
        record.landmark_id == request.landmark_id && selected.count(record.observation_id);
    // Tags detected in one image can be attached to adjacent odometry indices
    // as callbacks interleave. Condition on anchors from the exact same image
    // timestamp instead of requiring an accidentally identical pose index.
    const bool anchor = anchors.count(static_cast<int>(record.landmark_id)) &&
                        target_timestamps.count(record.timestamp_nanoseconds);
    if ((!target && !anchor) || record.tag_size <= 0. || record.camera_matrix[0] <= 0.) continue;
    const auto robot_key = GtsamBackend::pose_key(record.pose_index);
    const auto original_landmark_key = GtsamBackend::landmark_key(record.landmark_id);
    const auto landmark_key = target && !camera_hypothesis ? epoch_key : original_landmark_key;
    if (!values.exists(robot_key)) {
      const auto conditioned =
          target ? anchor_conditioned_robot_pose(snapshot, request, record.timestamp_nanoseconds)
                 : std::nullopt;
      values.insert(robot_key, conditioned.value_or(snapshot.values.at<gtsam::Pose2>(robot_key)));
    }
    if (!values.exists(landmark_key)) {
      if (landmark_key == epoch_key)
        values.insert(landmark_key, request.proposed_pose);
      else
        values.insert(landmark_key, snapshot.values.at<gtsam::Pose3>(original_landmark_key));
    }
    graph.add(std::make_shared<TagCornerFactor>(
        robot_key, landmark_key, correction_key, record.base_camera, record.image_corners,
        record.camera_matrix, record.distortion, record.tag_size,
        gtsam::noiseModel::Isotropic::Sigma(8, corner_sigma_pixels)));
    ++reprojection_count;
  }
  if (reprojection_count < 3) return std::numeric_limits<double>::infinity();
  if (camera_hypothesis) {
    for (const auto key : values.keys()) {
      if (key == correction_key) continue;
      if (gtsam::Symbol(key).chr() == 'x')
        graph.addPrior(key, values.at<gtsam::Pose2>(key),
                       gtsam::noiseModel::Isotropic::Sigma(3, 1e-5));
      else
        graph.addPrior(key, values.at<gtsam::Pose3>(key),
                       gtsam::noiseModel::Isotropic::Sigma(6, 1e-5));
    }
  } else {
    graph.addPrior(correction_key, gtsam::Pose3(), gtsam::noiseModel::Isotropic::Sigma(6, 1e-5));
    for (const auto id : anchors) {
      const auto key = GtsamBackend::landmark_key(id);
      if (values.exists(key))
        graph.addPrior(key, values.at<gtsam::Pose3>(key),
                       gtsam::noiseModel::Isotropic::Sigma(6, 1e-5));
    }
    for (const auto key : values.keys()) {
      if (gtsam::Symbol(key).chr() == 'x')
        // Anchor observations condition each viewpoint, but the already
        // localized robot trajectory must remain the metric reference for the
        // new landmark epoch. A loose prior lets monocular depth ambiguity be
        // absorbed as robot motion and can produce a reprojection-good but
        // metrically wrong landmark.
        graph.addPrior(key, values.at<gtsam::Pose2>(key),
                       gtsam::noiseModel::Isotropic::Sigma(3, robot_pose_sigma));
    }
  }
  try {
    gtsam::Values best_result;
    double best_error = std::numeric_limits<double>::infinity();
    // Planar-tag rotations can place LM in the wrong corner-reprojection basin
    // even when the leave-one-landmark-out pose is close to the moved tag.
    // Scenario rotations are world-yaw changes, not rotations about the tag's
    // local optical normal, so pre-compose deterministic 10/30/60 degree yaw
    // starts. Retain only the training-error minimum; the independent held-out
    // gate below is still solely responsible for authorizing a commit.
    const std::vector<double> yaw_offsets =
        camera_hypothesis ? std::vector<double>{0.}
                          : std::vector<double>{0.,         M_PI / 18., -M_PI / 18., M_PI / 6.,
                                                -M_PI / 6., M_PI / 3.,  -M_PI / 3.};
    const std::vector<gtsam::Pose3> yaw_bases =
        camera_hypothesis
            ? std::vector<gtsam::Pose3>{request.proposed_pose}
            : std::vector<gtsam::Pose3>{request.proposed_pose, request.reference_pose};
    for (const auto& yaw_base : yaw_bases) {
      for (const double yaw_offset : yaw_offsets) {
        auto initial = values;
        if (!camera_hypothesis && initial.exists(epoch_key)) {
          initial.update(epoch_key,
                         gtsam::Pose3(gtsam::Rot3::Rz(yaw_offset).compose(yaw_base.rotation()),
                                      yaw_base.translation()));
        }
        // A deterministic scenario-aligned start can already be better than
        // the LM endpoint when planar-tag ambiguity pulls the optimizer into a
        // mirrored corner basin. Preserve the finite start itself as a valid
        // candidate before attempting refinement.
        const double initial_error = graph.error(initial);
        if (std::isfinite(initial_error) && initial_error < best_error) {
          best_error = initial_error;
          best_result = initial;
        }
        const auto result = gtsam::LevenbergMarquardtOptimizer(graph, initial).optimize();
        const double error = graph.error(result);
        if (std::isfinite(error) && error < best_error) {
          best_error = error;
          best_result = result;
        }
      }
    }
    if (!std::isfinite(best_error)) return std::numeric_limits<double>::infinity();
    if (optimized_landmark && best_result.exists(epoch_key)) {
      // The anchor-only proposal is reconstructed without the target's
      // contaminated graph pose. The optimized corner objective above is
      // still required to distinguish landmark motion from camera error, but
      // its robot variables start from the live graph and can absorb a real
      // move by pulling the landmark into that graph's coupled basin. Do not
      // replace the independently reconstructed repair pose with that scoring
      // optimum; held-out corners below validate the proposal itself.
      *optimized_landmark = request.proposed_pose;
    }
    return best_error / static_cast<double>(reprojection_count);
  } catch (...) {
    return std::numeric_limits<double>::infinity();
  }
}

HeldOutError RepairScoring::held_out(const GraphSnapshot& snapshot,
                                     const RepairPlanRequest& request,
                                     const std::unordered_set<std::string>& held_out_ids,
                                     gtsam::Key landmark_key, double corner_sigma_pixels) {
  HeldOutError output{std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::infinity(), 0};
  // No independent data means unsupported validation, never a zero error.
  if (held_out_ids.empty()) return output;
  const auto correction_key = gtsam::Symbol('c', 0);
  gtsam::Values values;
  values.insert(correction_key, gtsam::Pose3());
  values.insert(landmark_key, snapshot.values.at<gtsam::Pose3>(landmark_key));
  double objective = 0., squared_pixels = 0.;
  for (const auto& record : snapshot.observations) {
    if (record.landmark_id != request.landmark_id || !held_out_ids.count(record.observation_id) ||
        record.tag_size <= 0. || record.camera_matrix[0] <= 0.)
      continue;
    const auto robot_key = GtsamBackend::pose_key(record.pose_index);
    if (!values.exists(robot_key)) {
      const auto conditioned =
          anchor_conditioned_robot_pose(snapshot, request, record.timestamp_nanoseconds);
      values.insert(robot_key, conditioned.value_or(snapshot.values.at<gtsam::Pose2>(robot_key)));
    }
    TagCornerFactor factor(robot_key, landmark_key, correction_key, record.base_camera,
                           record.image_corners, record.camera_matrix, record.distortion,
                           record.tag_size,
                           gtsam::noiseModel::Isotropic::Sigma(8, corner_sigma_pixels));
    const auto residual = factor.evaluateError(values.at<gtsam::Pose2>(robot_key),
                                               values.at<gtsam::Pose3>(landmark_key),
                                               values.at<gtsam::Pose3>(correction_key), {}, {}, {});
    if (!residual.allFinite()) return output;

    objective += factor.error(values);
    squared_pixels += residual.squaredNorm();
    ++output.count;
  }
  if (output.count) {
    output.objective = objective / static_cast<double>(output.count);
    output.pixel_rmse = std::sqrt(squared_pixels / (4. * output.count));
  }
  return output;
}

double RepairScoring::boundary_error_increase(
    const GraphSnapshot& before, const GraphSnapshot& after,
    const std::unordered_set<gtsam::Key>& adjustable_keys) {
  double before_error = 0.;
  double after_error = 0.;
  for (const auto& factor : before.graph) {
    if (!factor) continue;
    bool touches_adjustable = false;
    bool touches_fixed = false;
    for (const auto key : factor->keys()) {
      if (adjustable_keys.count(key))
        touches_adjustable = true;
      else
        touches_fixed = true;
    }
    if (!touches_adjustable || !touches_fixed) continue;
    const double initial = factor->error(before.values);
    const double optimized = factor->error(after.values);
    if (!std::isfinite(initial) || !std::isfinite(optimized))
      return std::numeric_limits<double>::infinity();
    before_error += initial;
    after_error += optimized;
  }
  return after_error - before_error;
}

struct RepairCandidate {
  GraphSnapshot snapshot;
  gtsam::Key repaired_landmark_key{};
  bool creates_epoch{};
};

RepairCandidate create_candidate(const GtsamBackend& backend, const GraphSnapshot& baseline,
                                 const RepairPlanRequest& request,
                                 const gtsam::Pose3& optimized_pose, const std::string& strategy) {
  const bool creates_epoch =
      strategy == "new_landmark_epoch" || strategy == "global_epoch_optimization";
  if (creates_epoch) {
    return {backend.create_epoch_candidate(baseline, request.landmark_id, request.proposed_epoch,
                                           optimized_pose, request.observation_ids),
            GtsamBackend::landmark_epoch_key(request.landmark_id, request.proposed_epoch), true};
  }
  if (strategy == "overwrite") {
    return {backend.create_overwrite_candidate(baseline, request.landmark_id, optimized_pose),
            GtsamBackend::landmark_key(request.landmark_id), false};
  }
  return {backend.create_discard_remap_candidate(baseline, request.landmark_id, optimized_pose,
                                                 request.observation_ids),
          GtsamBackend::landmark_key(request.landmark_id), false};
}

void validate_repair_planner_options(const RepairPlannerOptions& options) {
  // Reject unsafe thresholds and incompatible strategy/region combinations.
  const std::unordered_set<std::string> strategies{
      "new_landmark_epoch", "global_epoch_optimization", "overwrite", "discard_remap"};
  const std::unordered_set<std::string> policies{"connected_poses", "temporal_window",
                                                 "observation_induced", "global_graph"};
  if (options.corner_sigma_pixels <= 0. || options.movement_hypothesis_ratio <= 0. ||
      options.movement_hypothesis_ratio >= 1. || options.held_out_improvement_ratio <= 0. ||
      options.held_out_improvement_ratio >= 1. || options.maximum_held_out_pixel_rmse <= 0. ||
      options.boundary_prior_sigma <= 0. || options.hypothesis_robot_pose_sigma <= 0. ||
      options.minimum_viewpoint_translation < 0. || options.minimum_viewpoint_rotation < 0. ||
      options.maximum_local_factor_fraction <= 0. || options.maximum_local_factor_fraction > 1. ||
      options.minimum_held_out_viewpoints == 0 || !strategies.count(options.repair_strategy) ||
      !policies.count(options.region_policy) ||
      (options.repair_strategy == "new_landmark_epoch" && options.region_policy == "global_graph"))
    throw std::invalid_argument("invalid repair planner options");
}

RepairPlanner::RepairPlanner(RepairPlannerOptions options) : options_(std::move(options)) {
  validate_repair_planner_options(options_);
}

RepairPlan RepairPlanner::create(const GtsamBackend& backend,
                                 const RepairPlanRequest& request) const {
  RepairPlan plan;
  // Everything below operates on value snapshots, never the live backend.
  plan.baseline = backend.snapshot();
  const auto selection = select_repair_observations(
      plan.baseline, request, options_.minimum_held_out_viewpoints,
      options_.minimum_viewpoint_translation, options_.minimum_viewpoint_rotation);
  const auto& held_out_ids = selection.held_out_ids;
  const auto& held_out_viewpoints = selection.held_out_viewpoints;
  plan.held_out_observation_count = held_out_ids.size();
  const auto& fit_request = selection.fit_request;
  auto optimized_pose = request.proposed_pose;
  const double movement_error =
      RepairScoring::hypothesis(plan.baseline, fit_request, false, options_.corner_sigma_pixels,
                                options_.hypothesis_robot_pose_sigma, &optimized_pose);
  const double camera_error =
      RepairScoring::hypothesis(plan.baseline, fit_request, true, options_.corner_sigma_pixels,
                                options_.hypothesis_robot_pose_sigma);
  plan.movement_hypothesis_wins =
      std::isfinite(movement_error) && std::isfinite(camera_error) &&
      movement_error < camera_error * options_.movement_hypothesis_ratio;
  plan.optimized_landmark_pose = optimized_pose;
  plan.repair_strategy = options_.repair_strategy;
  plan.region_policy = options_.region_policy;
  auto repair_candidate =
      create_candidate(backend, plan.baseline, request, optimized_pose, options_.repair_strategy);
  auto candidate = std::move(repair_candidate.snapshot);
  plan.creates_epoch = repair_candidate.creates_epoch;
  plan.repaired_landmark_key = repair_candidate.repaired_landmark_key;
  const auto repaired_landmark_key = plan.repaired_landmark_key;
  plan.adjustable_keys.insert(repaired_landmark_key);

  // Exclude validation factors from both local fitting and the global oracle.
  std::unordered_set<std::size_t> held_out_factors;
  for (const auto& record : candidate.observations)
    if (record.landmark_id == request.landmark_id && held_out_ids.count(record.observation_id))
      held_out_factors.insert(record.factor_index);

  if (!request.adjustable_robot_pose_indices.empty()) {
    const auto [first_viewpoint, last_viewpoint] = std::minmax_element(
        request.adjustable_robot_pose_indices.begin(), request.adjustable_robot_pose_indices.end());
    const auto interval_width = *last_viewpoint - *first_viewpoint;
    const auto desired_first =
        interval_width > *first_viewpoint ? 0 : *first_viewpoint - interval_width;
    const auto desired_last =
        interval_width > std::numeric_limits<std::uint64_t>::max() - *last_viewpoint
            ? std::numeric_limits<std::uint64_t>::max()
            : *last_viewpoint + interval_width;
    const auto keys_for_interval = [&](std::uint64_t first, std::uint64_t last) {
      std::unordered_set<gtsam::Key> keys{repaired_landmark_key};
      for (const auto key : candidate.values.keys()) {
        const gtsam::Symbol symbol(key);
        if (symbol.chr() == 'x' && symbol.index() >= first && symbol.index() <= last)
          keys.insert(key);
      }
      return keys;
    };
    const auto estimated_local_factor_count =
        [&](const std::unordered_set<gtsam::Key>& adjustable_keys) {
          std::size_t factor_count = 0;
          std::unordered_set<gtsam::Key> involved;
          for (std::size_t index = 0; index < candidate.graph.size(); ++index) {
            if (held_out_factors.count(index)) continue;
            const auto& factor = candidate.graph.at(index);
            if (!factor) continue;
            bool touches = false;
            for (const auto key : factor->keys())
              touches = touches || adjustable_keys.count(key) != 0;
            if (!touches) continue;
            ++factor_count;
            involved.insert(factor->keys().begin(), factor->keys().end());
          }
          for (const auto key : involved)
            if (!adjustable_keys.count(key)) ++factor_count;
          return factor_count;
        };
    const auto factor_budget = static_cast<std::size_t>(std::floor(
        options_.maximum_local_factor_fraction * static_cast<double>(candidate.graph.size())));
    if (options_.region_policy == "observation_induced") {
      for (const auto index : request.adjustable_robot_pose_indices) {
        const auto key = GtsamBackend::pose_key(index);
        if (candidate.values.exists(key)) plan.adjustable_keys.insert(key);
      }
    } else {
      std::uint64_t region_first = *first_viewpoint;
      std::uint64_t region_last = *last_viewpoint;
      plan.adjustable_keys = keys_for_interval(region_first, region_last);
      if (options_.region_policy == "connected_poses") {
        // Grow symmetrically toward a one-interval halo, stopping at the
        // preregistered factor budget. temporal_window deliberately has no halo.
        while (region_first > desired_first || region_last < desired_last) {
          const auto next_first = region_first > desired_first ? region_first - 1 : region_first;
          const auto next_last = region_last < desired_last ? region_last + 1 : region_last;
          auto expanded = keys_for_interval(next_first, next_last);
          if (estimated_local_factor_count(expanded) > factor_budget) break;
          region_first = next_first;
          region_last = next_last;
          plan.adjustable_keys = std::move(expanded);
        }
      }
    }
    if (estimated_local_factor_count(plan.adjustable_keys) > factor_budget)
      throw std::invalid_argument(options_.region_policy == "connected_poses"
                                      ? "minimum connected repair region exceeds factor budget"
                                      : "minimum repair region exceeds factor budget");
  }

  // The full-graph oracle must fit the same training evidence as the localized
  // solver. Optimizing the oracle on held-out factors leaks validation data and
  // creates an artificially favorable error baseline.
  auto global_training = candidate;
  for (const auto factor_index : held_out_factors) global_training.graph.remove(factor_index);
  // The full solve is a scientific oracle, not automatically the commit result.
  GtsamBackend global;
  global.restore(global_training);
  plan.global_summary = global.optimize();
  const auto global_snapshot = global.snapshot();

  const bool global_candidate = options_.repair_strategy != "new_landmark_epoch";
  if (global_candidate) {
    plan.region_policy = "global_graph";
    plan.adjustable_keys.clear();
    for (const auto key : candidate.values.keys()) plan.adjustable_keys.insert(key);
    plan.local_summary = plan.global_summary;
    // Commit the complete candidate graph, including held-out factors that
    // were excluded from fitting. Only the optimized values come from the
    // training graph.
    plan.candidate = candidate;
    plan.candidate.values = global_snapshot.values;
  } else {
    GtsamBackend local;
    local.restore(candidate);
    // Refine nearby robot poses while retaining the corner-selected epoch pose.
    auto refinement_keys = plan.adjustable_keys;
    // The new epoch pose was estimated above from corner reprojection with
    // deterministic planar-rotation starts. Re-optimizing it immediately with
    // the pose/tag factors can discard that independently selected solution
    // and fall into the planar tag's mirrored basin. Keep the epoch fixed at
    // the hypothesis estimate while refining the observation-induced robot
    // neighborhood. The held-out corner gate below remains the independent
    // authority for accepting or rejecting that estimate.
    if (plan.creates_epoch && refinement_keys.size() > 1)
      refinement_keys.erase(repaired_landmark_key);
    plan.local_summary = local.optimize_localized(refinement_keys, options_.boundary_prior_sigma,
                                                  held_out_factors);
    plan.candidate = local.snapshot();
  }
  plan.candidate.map_version = plan.baseline.map_version;
  // H3 compares solution quality for the repaired epoch itself. Including
  // anchor and odometry conditioning factors rewards the global oracle for
  // changing healthy boundary variables which the repair is required to
  // preserve. Both value sets are therefore evaluated on exactly the same
  // non-held-out target-epoch factors; factor-count and runtime denominators
  // still describe the full local and global optimizations above.
  // Evaluate local/global values on identical repaired-epoch training factors.
  gtsam::NonlinearFactorGraph comparable_training_graph;
  for (const auto& factor : global_training.graph) {
    if (!factor) continue;
    if (std::find(factor->keys().begin(), factor->keys().end(), repaired_landmark_key) !=
        factor->keys().end())
      comparable_training_graph.push_back(factor);
  }
  plan.global_oracle_error = comparable_training_graph.error(global_snapshot.values);
  plan.local_oracle_comparable_error = comparable_training_graph.error(plan.candidate.values);
  if (held_out_viewpoints.size() >= options_.minimum_held_out_viewpoints) {
    const auto before = RepairScoring::held_out(plan.baseline, request, held_out_ids,
                                                GtsamBackend::landmark_key(request.landmark_id),
                                                options_.corner_sigma_pixels);
    const auto after = RepairScoring::held_out(plan.candidate, request, held_out_ids,
                                               repaired_landmark_key, options_.corner_sigma_pixels);
    plan.held_out_error_before = before.objective;
    plan.held_out_prediction_error = after.objective;
    plan.held_out_pixel_rmse_before = before.pixel_rmse;
    plan.held_out_pixel_rmse_after = after.pixel_rmse;
    plan.held_out_validation_passed =
        after.count >= options_.minimum_held_out_viewpoints &&
        std::isfinite(plan.held_out_pixel_rmse_after) &&
        plan.held_out_pixel_rmse_after <= options_.maximum_held_out_pixel_rmse &&
        plan.held_out_pixel_rmse_after <
            plan.held_out_pixel_rmse_before * options_.held_out_improvement_ratio;
  }
  try {
    GtsamBackend validation;
    validation.restore(plan.candidate);
    const auto covariance = validation.marginal_covariance(repaired_landmark_key);
    plan.covariance_valid = covariance.rows() == 6 && covariance.cols() == 6 &&
                            covariance.allFinite() && (covariance.diagonal().array() > 0.).all();
  } catch (const std::exception&) {
    plan.covariance_valid = false;
  }
  // Compare the same candidate boundary factors immediately before and after
  // localized optimization. This reports actual coupling damage rather than
  // treating an unevaluated boundary as a perfect zero-error result.
  plan.boundary_error_increase =
      RepairScoring::boundary_error_increase(candidate, plan.candidate, plan.adjustable_keys);
  // Measure any unauthorized change outside the declared adjustable region.
  double squared_drift = 0.;
  std::size_t unaffected_count = 0;
  for (const auto key : plan.baseline.values.keys()) {
    if (plan.adjustable_keys.count(key) || !plan.candidate.values.exists(key)) continue;
    double drift = 0.;
    if (gtsam::Symbol(key).chr() == 'x') {
      drift = gtsam::Pose2::Logmap(plan.baseline.values.at<gtsam::Pose2>(key).between(
                                       plan.candidate.values.at<gtsam::Pose2>(key)))
                  .norm();
    } else if (gtsam::Symbol(key).chr() == 'l' || gtsam::Symbol(key).chr() == 'e') {
      drift = gtsam::Pose3::Logmap(plan.baseline.values.at<gtsam::Pose3>(key).between(
                                       plan.candidate.values.at<gtsam::Pose3>(key)))
                  .norm();
    } else {
      continue;
    }
    squared_drift += drift * drift;
    ++unaffected_count;
  }
  plan.unaffected_state_drift = unaffected_count ? std::sqrt(squared_drift / unaffected_count) : 0.;
  return plan;
}

}  // namespace robot_mapping
