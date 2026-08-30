#pragma once

// Policy-free ownership API for graph values, factors, observation provenance,
// full/local optimization, immutable snapshots, landmark epochs, and commits.

#include <gtsam/geometry/Pose2.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Key.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace robot_mapping {

struct OptimizationSummary {
  std::size_t factor_count{};
  std::size_t value_count{};
  double initial_error{};
  double final_error{};
  double duration_seconds{};
};

struct ObservationFactorRecord {
  std::string observation_id;
  std::int64_t timestamp_nanoseconds{};
  std::size_t factor_index{};
  std::uint64_t pose_index{};
  std::uint64_t landmark_id{};
  std::uint32_t epoch{};
  std::array<double, 8> image_corners{};
  std::array<double, 9> camera_matrix{};
  std::array<double, 5> distortion{};
  double tag_size{};
  gtsam::Pose3 base_camera;
};

struct GraphSnapshot {
  std::uint64_t id{};
  std::uint64_t map_version{};
  gtsam::NonlinearFactorGraph graph;
  gtsam::Values values;
  std::vector<ObservationFactorRecord> observations;
};

struct FactorDiagnostic {
  std::size_t factor_index{};
  std::vector<gtsam::Key> keys;
  gtsam::Vector whitened_residual;
  double whitened_squared_error{};
};

// Minimal graph mechanics only. Observation association, health inference,
// landmark epochs, and repair policy intentionally live outside this class.
class GtsamBackend {
 public:
  static gtsam::Key pose_key(std::uint64_t index);
  static gtsam::Key landmark_key(std::uint64_t id);
  static gtsam::Key landmark_epoch_key(std::uint64_t id, std::uint32_t epoch);

  void add_pose_prior(std::uint64_t index, const gtsam::Pose2& initial,
                      const std::array<double, 3>& sigmas);
  void add_odometry(std::uint64_t from, std::uint64_t to, const gtsam::Pose2& measurement,
                    const gtsam::Pose2& initial_to, const std::array<double, 3>& sigmas);
  void add_landmark_prior(std::uint64_t id, const gtsam::Pose3& initial,
                          const std::array<double, 6>& sigmas);
  void add_landmark_initial(std::uint64_t id, const gtsam::Pose3& initial);
  void add_tag_observation(std::uint64_t pose_index, std::uint64_t landmark_id,
                           const gtsam::Pose3& measured_camera_tag, const gtsam::Pose3& base_camera,
                           const std::array<double, 6>& sigmas,
                           const std::string& observation_id = {}, std::uint32_t epoch = 0,
                           const std::string& robust_model = "least_squares",
                           double robust_scale = 1.0,
                           const std::array<double, 8>& image_corners = {},
                           const std::array<double, 9>& camera_matrix = {},
                           const std::array<double, 5>& distortion = {}, double tag_size = 0.,
                           std::int64_t timestamp_nanoseconds = 0);
  GraphSnapshot create_epoch_candidate(const GraphSnapshot& baseline, std::uint64_t landmark_id,
                                       std::uint32_t epoch, const gtsam::Pose3& initial,
                                       const std::vector<std::string>& observation_ids) const;
  GraphSnapshot create_overwrite_candidate(const GraphSnapshot& baseline, std::uint64_t landmark_id,
                                           const gtsam::Pose3& initial) const;
  GraphSnapshot create_discard_remap_candidate(
      const GraphSnapshot& baseline, std::uint64_t landmark_id, const gtsam::Pose3& initial,
      const std::vector<std::string>& observation_ids) const;

  OptimizationSummary optimize();
  OptimizationSummary optimize_localized(
      const std::unordered_set<gtsam::Key>& adjustable_keys, double boundary_prior_sigma = 1e-6,
      const std::unordered_set<std::size_t>& excluded_factors = {});
  std::vector<FactorDiagnostic> factor_diagnostics() const;
  gtsam::Matrix marginal_covariance(gtsam::Key key) const;
  GraphSnapshot snapshot() const;
  void restore(const GraphSnapshot& snapshot);
  void commit_candidate(const GraphSnapshot& candidate);
  bool contains(gtsam::Key key) const;
  const gtsam::Values& estimate() const;
  const gtsam::NonlinearFactorGraph& graph() const;
  std::uint64_t map_version() const { return map_version_; }
  const std::vector<ObservationFactorRecord>& observation_records() const { return observations_; }

 private:
  gtsam::NonlinearFactorGraph graph_;
  gtsam::Values initial_;
  gtsam::Values estimate_;
  mutable std::uint64_t next_snapshot_id_{1};
  std::uint64_t map_version_{0};
  std::vector<ObservationFactorRecord> observations_;
};

}  // namespace robot_mapping
