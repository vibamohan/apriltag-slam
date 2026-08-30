#pragma once

// Five-state hidden-state model. Transition probabilities provide persistence;
// Gaussian emissions fuse residual, quality, neighbor, geometry, and detection.

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace robot_mapping {

enum class HealthState : std::uint8_t {
  HEALTHY,
  MOVED,
  ROBOT_FAULT,
  MISSING,
  OCCLUDED_OR_DEGRADED,
  COUNT
};

constexpr std::size_t kHealthStateCount = static_cast<std::size_t>(HealthState::COUNT);
using HealthProbability = std::array<double, kHealthStateCount>;

constexpr std::size_t index(HealthState state) { return static_cast<std::size_t>(state); }
constexpr std::uint8_t wire_value(HealthState state) { return static_cast<std::uint8_t>(state); }

struct HealthEvidence {
  double log_mahalanobis{};
  double quality{};
  double neighbor_inconsistency{};
  double candidate_pose_dispersion{};
  bool detected{true};
};

struct HealthBelief {
  HealthProbability probability{0.94, 0.02, 0.01, 0.01, 0.02};
};

struct HealthModelParameters {
  std::vector<double> transition_matrix;
  std::vector<double> emission_means;
  std::vector<double> emission_stddevs;
};

class LandmarkHealthModel {
 public:
  explicit LandmarkHealthModel(HealthModelParameters parameters);

  void update(HealthBelief& belief, const HealthEvidence& evidence) const;
  void update_missed_detection(HealthBelief& belief, double detection_probability,
                               bool persistent_missing = false) const;
  static HealthState most_likely(const HealthBelief& belief);
  static double entropy(const HealthBelief& belief);

 private:
  HealthProbability predict(const HealthProbability& probability) const;
  void update_log_likelihood(HealthBelief& belief, const HealthProbability& log_likelihood) const;

  HealthModelParameters parameters_;
};

}  // namespace robot_mapping
