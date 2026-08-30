#include "robot_mapping/landmark_health_model.hpp"

/* Five-state Bayesian filter. predict() applies normalized transition rows;
 * update() evaluates independent Gaussian emissions in log space;
 * update_log_likelihood() performs stable posterior normalization; and the
 * miss path explicitly separates temporary occlusion from persistent absence. */

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace robot_mapping {

LandmarkHealthModel::LandmarkHealthModel(HealthModelParameters parameters)
    : parameters_(std::move(parameters)) {
  const auto emission_count = kHealthStateCount * 5;
  if (parameters_.transition_matrix.size() != kHealthStateCount * kHealthStateCount ||
      parameters_.emission_means.size() != emission_count ||
      parameters_.emission_stddevs.size() != emission_count) {
    throw std::invalid_argument("landmark health model parameter dimensions are invalid");
  }
  if (std::any_of(parameters_.transition_matrix.begin(), parameters_.transition_matrix.end(),
                  [](double value) { return !std::isfinite(value) || value < 0.; }) ||
      std::any_of(parameters_.emission_stddevs.begin(), parameters_.emission_stddevs.end(),
                  [](double value) { return !std::isfinite(value) || value <= 0.; })) {
    throw std::invalid_argument("landmark health model parameters must be finite and nonnegative");
  }
}

HealthProbability LandmarkHealthModel::predict(const HealthProbability& probability) const {
  // Multiply the current row-vector belief by the row-normalized transition matrix.
  HealthProbability predicted{};
  for (std::size_t from = 0; from < kHealthStateCount; ++from) {
    const auto begin = parameters_.transition_matrix.begin() + from * kHealthStateCount;
    const double row_sum = std::accumulate(begin, begin + kHealthStateCount, 0.);
    if (row_sum <= 0.) throw std::invalid_argument("transition row must have positive mass");
    for (std::size_t to = 0; to < kHealthStateCount; ++to) {
      predicted[to] += probability[from] * begin[to] / row_sum;
    }
  }
  return predicted;
}

void LandmarkHealthModel::update_log_likelihood(HealthBelief& belief,
                                                const HealthProbability& log_likelihood) const {
  // Temporal prior is established before incorporating the current measurement.
  const auto predicted = predict(belief.probability);
  HealthProbability log_weight{};
  double maximum = -std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < kHealthStateCount; ++i) {
    log_weight[i] = std::log(std::max(predicted[i], 1e-12)) + log_likelihood[i];
    maximum = std::max(maximum, log_weight[i]);
  }
  double normalizer = 0.;
  for (std::size_t i = 0; i < kHealthStateCount; ++i) {
    normalizer += belief.probability[i] = std::exp(log_weight[i] - maximum);
  }
  for (double& probability : belief.probability) probability /= normalizer;
}

void LandmarkHealthModel::update(HealthBelief& belief, const HealthEvidence& evidence) const {
  const std::array<double, 5> features{
      evidence.log_mahalanobis, evidence.quality, evidence.neighbor_inconsistency,
      evidence.candidate_pose_dispersion, evidence.detected ? 1. : 0.};
  HealthProbability log_likelihood{};
  for (std::size_t condition = 0; condition < kHealthStateCount; ++condition) {
    double value = 0.;
    for (std::size_t feature = 0; feature < features.size(); ++feature) {
      const auto offset = condition * features.size() + feature;
      const double sigma = std::max(.05, parameters_.emission_stddevs[offset]);
      const double z = (features[feature] - parameters_.emission_means[offset]) / sigma;
      value += -.5 * z * z - std::log(sigma);
    }
    log_likelihood[condition] = std::max(-100., value);
  }
  update_log_likelihood(belief, log_likelihood);
}

void LandmarkHealthModel::update_missed_detection(HealthBelief& belief,
                                                  double detection_probability,
                                                  bool persistent_missing) const {
  const double p_detect = std::clamp(detection_probability, 0., 1.);
  HealthProbability likelihood{};
  likelihood[index(HealthState::HEALTHY)] = std::max(1e-6, .1 * (1. - p_detect));
  likelihood[index(HealthState::MOVED)] = .05;
  likelihood[index(HealthState::ROBOT_FAULT)] = .02;
  // A single camera cannot causally distinguish a newly removed landmark from
  // an unmodelled occluder using absence alone. Treat repeated short-horizon
  // expected misses as occlusion/degradation and promote them to MISSING only
  // after a separately configured persistence horizon.
  likelihood[index(HealthState::MISSING)] = persistent_missing ? std::max(.5, p_detect) : .02;
  likelihood[index(HealthState::OCCLUDED_OR_DEGRADED)] =
      persistent_missing ? .02 : std::max(.5, p_detect);
  for (double& value : likelihood) value = std::log(value);
  update_log_likelihood(belief, likelihood);
  // Absence alone is not causal evidence of permanent removal before the
  // explicit persistence horizon.  Keep all absence posterior mass in the
  // temporary class until that gate, then promote the accumulated mass.  This
  // prevents transition priors from leaking MISSING labels on short occlusions.
  const auto missing = index(HealthState::MISSING);
  const auto temporary = index(HealthState::OCCLUDED_OR_DEGRADED);
  if (persistent_missing) {
    belief.probability[missing] += belief.probability[temporary];
    belief.probability[temporary] = 0.;
  } else {
    belief.probability[temporary] += belief.probability[missing];
    belief.probability[missing] = 0.;
  }
}

HealthState LandmarkHealthModel::most_likely(const HealthBelief& belief) {
  return static_cast<HealthState>(
      std::distance(belief.probability.begin(),
                    std::max_element(belief.probability.begin(), belief.probability.end())));
}

double LandmarkHealthModel::entropy(const HealthBelief& belief) {
  double result = 0.;
  for (const double probability : belief.probability) {
    if (probability > 0.) result -= probability * std::log(probability);
  }
  return result;
}

}  // namespace robot_mapping
