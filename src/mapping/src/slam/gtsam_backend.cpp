#include "robot_mapping/gtsam_backend.hpp"

/*
 * LINE-BY-LINE READING MAP
 * ------------------------
 * This is the policy-free graph storage layer.  The include block imports
 * GTSAM factors/solvers plus the two project-specific tag factors.  The small
 * anonymous-namespace helpers build and validate diagonal noise models.  The
 * key helpers then reserve `x` for robot poses, `l` for original landmarks,
 * `e` for later landmark epochs, and `s` for switch variables.
 *
 * Every add_* function follows the same sequence: derive keys, reject invalid
 * topology, validate uncertainty, insert an initial value, mirror it into an
 * existing estimate, and finally append the factor.  Observation insertion
 * additionally records the raw image/calibration provenance needed by repair.
 *
 * Candidate functions copy a GraphSnapshot before editing it, so planning can
 * never mutate the live map.  optimize() solves the entire graph;
 * optimize_localized() builds the factor-induced subgraph, pins exterior keys
 * with tight priors, solves it, and copies back only authorized keys.  The last
 * methods expose residuals/marginals and implement snapshot, restore, and the
 * version-checked atomic commit.
 */

#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/LossFunctions.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <unordered_set>

#include "robot_mapping/switchable_tag_observation_factor.hpp"
#include "robot_mapping/tag_observation_factor.hpp"

namespace robot_mapping {
namespace {

gtsam::SharedNoiseModel diagonal_noise(const std::array<double, 3>& sigmas) {
  // Pose2 uncertainty is ordered x, y, yaw.
  return gtsam::noiseModel::Diagonal::Sigmas(
      (gtsam::Vector(3) << sigmas[0], sigmas[1], sigmas[2]).finished());
}

gtsam::SharedNoiseModel diagonal_noise(const std::array<double, 6>& sigmas) {
  // Project tag uncertainty is ordered translation then rotation.
  return gtsam::noiseModel::Diagonal::Sigmas(
      (gtsam::Vector(6) << sigmas[0], sigmas[1], sigmas[2], sigmas[3], sigmas[4], sigmas[5])
          .finished());
}

void require_positive(const gtsam::SharedNoiseModel& model) {
  // Nonpositive sigma would make whitening undefined or singular.
  const auto diagonal = std::dynamic_pointer_cast<gtsam::noiseModel::Diagonal>(model);
  if (!diagonal || (diagonal->sigmas().array() <= 0.0).any()) {
    throw std::invalid_argument("GTSAM noise sigmas must be positive");
  }
}

}  // namespace

// Robot trajectory variables are x0, x1, ... .
gtsam::Key GtsamBackend::pose_key(std::uint64_t index) { return gtsam::Symbol('x', index); }

// Epoch-zero landmark variables retain the readable l<tag-id> encoding.
gtsam::Key GtsamBackend::landmark_key(std::uint64_t id) { return gtsam::Symbol('l', id); }

gtsam::Key GtsamBackend::landmark_epoch_key(std::uint64_t id, std::uint32_t epoch) {
  // Preserve the original key for epoch zero and pack later epochs under `e`.
  if (epoch == 0) {
    return landmark_key(id);
  }
  if (id > 0xffffffffULL || epoch > 0x7fffffffU) {
    throw std::out_of_range("landmark epoch key exceeds encoding range");
  }
  return gtsam::Symbol('e', (id << 31U) | epoch);
}

void GtsamBackend::add_pose_prior(std::uint64_t index, const gtsam::Pose2& initial,
                                  const std::array<double, 3>& sigmas) {
  const auto key = pose_key(index);
  if (initial_.exists(key)) {
    throw std::invalid_argument("pose key already exists");
  }
  const auto noise = diagonal_noise(sigmas);
  require_positive(noise);
  // Insert the variable before its prior so the graph and values stay aligned.
  initial_.insert(key, initial);
  if (!estimate_.empty()) estimate_.insert(key, initial);
  graph_.addPrior(key, initial, noise);
}

void GtsamBackend::add_odometry(std::uint64_t from, std::uint64_t to,
                                const gtsam::Pose2& measurement, const gtsam::Pose2& initial_to,
                                const std::array<double, 3>& sigmas) {
  const auto from_key = pose_key(from);
  const auto to_key = pose_key(to);
  if (!initial_.exists(from_key)) {
    throw std::invalid_argument("odometry source pose does not exist");
  }
  if (initial_.exists(to_key)) {
    throw std::invalid_argument("odometry destination pose already exists");
  }
  const auto noise = diagonal_noise(sigmas);
  require_positive(noise);
  initial_.insert(to_key, initial_to);
  if (!estimate_.empty()) estimate_.insert(to_key, initial_to);
  // Relative odometry connects consecutive planar robot states.
  graph_.add(gtsam::BetweenFactor<gtsam::Pose2>(from_key, to_key, measurement, noise));
}

void GtsamBackend::add_landmark_prior(std::uint64_t id, const gtsam::Pose3& initial,
                                      const std::array<double, 6>& sigmas) {
  const auto key = landmark_key(id);
  if (initial_.exists(key)) {
    throw std::invalid_argument("landmark key already exists");
  }
  const auto noise = diagonal_noise(sigmas);
  require_positive(noise);
  initial_.insert(key, initial);
  if (!estimate_.empty()) estimate_.insert(key, initial);
  graph_.addPrior(key, initial, noise);
}

void GtsamBackend::add_landmark_initial(std::uint64_t id, const gtsam::Pose3& initial) {
  // Unlike add_landmark_prior, this seeds a free landmark without anchoring it.
  const auto key = landmark_key(id);
  if (initial_.exists(key)) {
    throw std::invalid_argument("landmark key already exists");
  }
  initial_.insert(key, initial);
  if (!estimate_.empty()) estimate_.insert(key, initial);
}

void GtsamBackend::add_tag_observation(
    std::uint64_t pose_index, std::uint64_t landmark_id, const gtsam::Pose3& measured_camera_tag,
    const gtsam::Pose3& base_camera, const std::array<double, 6>& sigmas,
    const std::string& observation_id, std::uint32_t epoch, const std::string& robust_model,
    double robust_scale, const std::array<double, 8>& image_corners,
    const std::array<double, 9>& camera_matrix, const std::array<double, 5>& distortion,
    double tag_size, std::int64_t timestamp_nanoseconds) {
  const auto robot_key = pose_key(pose_index);
  const auto tag_key = landmark_epoch_key(landmark_id, epoch);
  if (!initial_.exists(robot_key)) {
    throw std::invalid_argument("tag observation robot pose does not exist");
  }
  if (!initial_.exists(tag_key)) {
    throw std::invalid_argument("tag observation landmark does not exist");
  }
  // Convert observation covariance into the factor whitening model.
  auto noise = diagonal_noise(sigmas);
  require_positive(noise);
  if (robust_scale <= 0.) throw std::invalid_argument("robust scale must be positive");
  if (robust_model == "dcs")
    noise = gtsam::noiseModel::Robust::Create(
        gtsam::noiseModel::mEstimator::DCS::Create(robust_scale), noise);
  else if (robust_model == "huber")
    noise = gtsam::noiseModel::Robust::Create(
        gtsam::noiseModel::mEstimator::Huber::Create(robust_scale), noise);
  // Robust modes alter how a bad observation contributes, not its geometry.
  if (robust_model == "switchable_constraints") {
    auto switch_key = gtsam::Symbol('s', observations_.size());
    initial_.insert(switch_key, 4.0);
    if (!estimate_.empty()) estimate_.insert(switch_key, 4.0);
    graph_.addPrior<double>(switch_key, 4.0, gtsam::noiseModel::Isotropic::Sigma(1, 1.0));
    graph_.add(std::make_shared<SwitchableTagObservationFactor>(
        robot_key, tag_key, switch_key, measured_camera_tag, base_camera, noise));
  } else if (robust_model == "least_squares" || robust_model == "dcs" || robust_model == "huber")
    graph_.add(std::make_shared<TagObservationFactor>(robot_key, tag_key, measured_camera_tag,
                                                      base_camera, noise));
  else
    throw std::invalid_argument("unknown robust observation model");
  observations_.push_back({observation_id, timestamp_nanoseconds, graph_.size() - 1, pose_index,
                           landmark_id, epoch, image_corners, camera_matrix, distortion, tag_size,
                           base_camera});
}

GraphSnapshot GtsamBackend::create_epoch_candidate(
    const GraphSnapshot& baseline, std::uint64_t landmark_id, std::uint32_t epoch,
    const gtsam::Pose3& initial, const std::vector<std::string>& observation_ids) const {
  if (baseline.map_version != map_version_) throw std::invalid_argument("stale repair baseline");
  GraphSnapshot candidate = baseline;
  const auto epoch_key = landmark_epoch_key(landmark_id, epoch);
  if (candidate.values.exists(epoch_key)) throw std::invalid_argument("landmark epoch exists");
  candidate.values.insert(epoch_key, initial);
  std::unordered_set<std::string> selected(observation_ids.begin(), observation_ids.end());
  std::size_t reassigned = 0;
  for (const auto& record : observations_) {
    if (record.landmark_id != landmark_id || !selected.count(record.observation_id)) continue;
    const auto old =
        std::dynamic_pointer_cast<TagObservationFactor>(candidate.graph.at(record.factor_index));
    if (!old) throw std::logic_error("observation record does not reference tag factor");
    candidate.graph.replace(record.factor_index,
                            std::make_shared<TagObservationFactor>(
                                pose_key(record.pose_index), epoch_key, old->measurement(),
                                old->base_camera(), old->noiseModel()));
    for (auto& candidate_record : candidate.observations) {
      if (candidate_record.factor_index == record.factor_index) candidate_record.epoch = epoch;
    }
    ++reassigned;
  }
  if (reassigned == 0)
    throw std::invalid_argument("proposal has no known post-change observations");
  return candidate;
}

GraphSnapshot GtsamBackend::create_overwrite_candidate(const GraphSnapshot& baseline,
                                                       std::uint64_t landmark_id,
                                                       const gtsam::Pose3& initial) const {
  if (baseline.map_version != map_version_) throw std::invalid_argument("stale repair baseline");
  GraphSnapshot candidate = baseline;
  const auto key = landmark_key(landmark_id);
  if (!candidate.values.exists(key)) throw std::invalid_argument("landmark does not exist");
  candidate.values.update(key, initial);
  return candidate;
}

GraphSnapshot GtsamBackend::create_discard_remap_candidate(
    const GraphSnapshot& baseline, std::uint64_t landmark_id, const gtsam::Pose3& initial,
    const std::vector<std::string>& observation_ids) const {
  if (baseline.map_version != map_version_) throw std::invalid_argument("stale repair baseline");
  GraphSnapshot candidate = baseline;
  const auto key = landmark_key(landmark_id);
  if (!candidate.values.exists(key)) throw std::invalid_argument("landmark does not exist");
  candidate.values.update(key, initial);
  std::unordered_set<std::string> selected(observation_ids.begin(), observation_ids.end());
  std::size_t retained = 0;
  for (const auto& record : baseline.observations) {
    if (record.landmark_id != landmark_id) continue;
    if (selected.count(record.observation_id)) {
      ++retained;
      continue;
    }
    candidate.graph.remove(record.factor_index);
  }
  if (retained == 0) throw std::invalid_argument("proposal has no known post-change observations");
  candidate.observations.erase(
      std::remove_if(candidate.observations.begin(), candidate.observations.end(),
                     [landmark_id, &selected](const auto& record) {
                       return record.landmark_id == landmark_id &&
                              !selected.count(record.observation_id);
                     }),
      candidate.observations.end());
  return candidate;
}

OptimizationSummary GtsamBackend::optimize() {
  // Full optimization is the reference solve used by normal SLAM and oracle evaluation.
  if (graph_.empty() || initial_.empty()) {
    throw std::logic_error("cannot optimize an empty graph");
  }
  OptimizationSummary summary;
  const auto started = std::chrono::steady_clock::now();
  summary.factor_count = std::count_if(graph_.begin(), graph_.end(),
                                       [](const auto& factor) { return factor != nullptr; });
  summary.value_count = initial_.size();
  const gtsam::Values& source = estimate_.empty() ? initial_ : estimate_;
  summary.initial_error = graph_.error(source);
  estimate_ = gtsam::LevenbergMarquardtOptimizer(graph_, source).optimize();
  initial_ = estimate_;
  summary.final_error = graph_.error(estimate_);
  summary.duration_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  return summary;
}

OptimizationSummary GtsamBackend::optimize_localized(
    const std::unordered_set<gtsam::Key>& adjustable_keys, double boundary_prior_sigma,
    const std::unordered_set<std::size_t>& excluded_factors) {
  if (adjustable_keys.empty() || boundary_prior_sigma <= 0.0) {
    throw std::invalid_argument("localized optimization needs keys and positive boundary sigma");
  }
  const gtsam::Values& source = estimate_.empty() ? initial_ : estimate_;
  // Build only the factors incident to adjustable variables.
  gtsam::NonlinearFactorGraph local_graph;
  gtsam::Values local_values;
  std::unordered_set<gtsam::Key> involved;
  for (std::size_t factor_index = 0; factor_index < graph_.size(); ++factor_index) {
    if (excluded_factors.count(factor_index)) continue;
    const auto& factor = graph_.at(factor_index);
    if (!factor) continue;
    bool touches = false;
    for (const auto key : factor->keys()) touches |= adjustable_keys.count(key) != 0;
    if (!touches) continue;
    local_graph.push_back(factor);
    involved.insert(factor->keys().begin(), factor->keys().end());
  }
  if (local_graph.empty()) throw std::invalid_argument("no factors touch localized keys");
  for (const auto key : involved) {
    if (!source.exists(key)) throw std::logic_error("localized factor references missing value");
    if (gtsam::Symbol(key).chr() == 'x')
      local_values.insert(key, source.at<gtsam::Pose2>(key));
    else
      local_values.insert(key, source.at<gtsam::Pose3>(key));
    if (adjustable_keys.count(key) == 0) {
      if (gtsam::Symbol(key).chr() == 'x') {
        local_graph.addPrior(key, source.at<gtsam::Pose2>(key),
                             gtsam::noiseModel::Isotropic::Sigma(3, boundary_prior_sigma));
      } else {
        local_graph.addPrior(key, source.at<gtsam::Pose3>(key),
                             gtsam::noiseModel::Isotropic::Sigma(6, boundary_prior_sigma));
      }
    }
  }
  OptimizationSummary summary{local_graph.size(), local_values.size(),
                              local_graph.error(local_values), 0.0, 0.0};
  const auto started = std::chrono::steady_clock::now();
  const auto result = gtsam::LevenbergMarquardtOptimizer(local_graph, local_values).optimize();
  summary.final_error = local_graph.error(result);
  summary.duration_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  if (estimate_.empty()) estimate_ = source;
  // Only approved interior estimates may flow back into the candidate map.
  for (const auto key : adjustable_keys) {
    if (!result.exists(key)) continue;
    if (gtsam::Symbol(key).chr() == 'x')
      estimate_.update(key, result.at<gtsam::Pose2>(key));
    else
      estimate_.update(key, result.at<gtsam::Pose3>(key));
  }
  initial_ = estimate_;
  return summary;
}

std::vector<FactorDiagnostic> GtsamBackend::factor_diagnostics() const {
  const gtsam::Values& values = estimate_.empty() ? initial_ : estimate_;
  std::vector<FactorDiagnostic> output;
  output.reserve(graph_.size());
  for (std::size_t i = 0; i < graph_.size(); ++i) {
    const auto& factor = graph_.at(i);
    if (!factor || !factor->active(values)) continue;
    const auto noise_factor = std::dynamic_pointer_cast<gtsam::NoiseModelFactor>(factor);
    if (!noise_factor) continue;
    const auto raw = noise_factor->unwhitenedError(values);
    const auto whitened =
        noise_factor->noiseModel() ? noise_factor->noiseModel()->whiten(raw) : raw;
    FactorDiagnostic diagnostic;
    diagnostic.factor_index = i;
    diagnostic.keys.assign(factor->keys().begin(), factor->keys().end());
    diagnostic.whitened_residual = whitened;
    diagnostic.whitened_squared_error = whitened.squaredNorm();
    output.push_back(std::move(diagnostic));
  }
  return output;
}

gtsam::Matrix GtsamBackend::marginal_covariance(gtsam::Key key) const {
  const gtsam::Values& values = estimate_.empty() ? initial_ : estimate_;
  if (!values.exists(key)) throw std::out_of_range("marginal key does not exist");
  return gtsam::Marginals(graph_, values).marginalCovariance(key);
}

GraphSnapshot GtsamBackend::snapshot() const {
  // A snapshot is a self-contained, immutable-by-convention transaction input.
  GraphSnapshot result;
  result.id = next_snapshot_id_++;
  result.map_version = map_version_;
  result.graph = graph_;
  result.values = estimate_.empty() ? initial_ : estimate_;
  result.observations = observations_;
  return result;
}

void GtsamBackend::restore(const GraphSnapshot& snapshot) {
  graph_ = snapshot.graph;
  initial_ = snapshot.values;
  estimate_ = snapshot.values;
  observations_ = snapshot.observations;
  map_version_ = snapshot.map_version;
}

void GtsamBackend::commit_candidate(const GraphSnapshot& candidate) {
  // Reject stale optimistic transactions before replacing live graph state.
  if (candidate.map_version != map_version_) {
    throw std::invalid_argument("candidate was built from a stale map version");
  }
  graph_ = candidate.graph;
  initial_ = candidate.values;
  estimate_ = candidate.values;
  observations_ = candidate.observations;
  ++map_version_;
}

bool GtsamBackend::contains(gtsam::Key key) const { return initial_.exists(key); }

const gtsam::Values& GtsamBackend::estimate() const {
  return estimate_.empty() ? initial_ : estimate_;
}

const gtsam::NonlinearFactorGraph& GtsamBackend::graph() const { return graph_; }

}  // namespace robot_mapping
