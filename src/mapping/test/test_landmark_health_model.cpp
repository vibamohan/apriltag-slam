#include <gtest/gtest.h>
/* Deterministic unit tests for posterior normalization, all causal diagnoses,
 * geometric evidence thresholds, peer dominance, candidate stability, miss
 * timing, post-repair grace, and proposal lifecycle. */

#include <cmath>
#include <numeric>

#include "robot_mapping/health_evidence.hpp"
#include "robot_mapping/health_state_machine.hpp"
#include "robot_mapping/landmark_health_model.hpp"

namespace robot_mapping {
namespace {

HealthModelParameters test_parameters() {
  HealthModelParameters parameters;
  parameters.transition_matrix.assign(kHealthStateCount * kHealthStateCount, 0.01);
  for (std::size_t state = 0; state < kHealthStateCount; ++state) {
    parameters.transition_matrix[state * kHealthStateCount + state] = 0.94;
  }
  parameters.emission_means = {
      .2,  .9, .05, .05, 1.,  // healthy
      3.5, .9, .10, .40, 1.,  // moved
      3.5, .8, .80, .30, 1.,  // robot fault
      .2,  .5, .10, .10, 0.,  // missing,
      1.0, .2, .20, .20, .4   // occluded or degraded
  };
  parameters.emission_stddevs.assign(kHealthStateCount * 5, 0.25);
  return parameters;
}

TEST(LandmarkHealthModel, KeepsPosteriorNormalizedAndClassifiesHealthyEvidence) {
  LandmarkHealthModel model(test_parameters());
  HealthBelief belief;

  for (int i = 0; i < 3; ++i) model.update(belief, {.2, .9, .05, .05, true});

  EXPECT_NEAR(std::accumulate(belief.probability.begin(), belief.probability.end(), 0.), 1., 1e-12);
  EXPECT_EQ(model.most_likely(belief), HealthState::HEALTHY);
  EXPECT_TRUE(std::isfinite(model.entropy(belief)));
}

TEST(LandmarkHealthModel, ClassifiesMovedLandmark) {
  LandmarkHealthModel model(test_parameters());
  HealthBelief moved;
  for (int i = 0; i < 4; ++i) {
    model.update(moved, {3.5, .9, .10, .40, true});
  }

  EXPECT_EQ(model.most_likely(moved), HealthState::MOVED);
}

TEST(LandmarkHealthModel, RepeatedHighProbabilityMissesFavorAbsence) {
  LandmarkHealthModel model(test_parameters());
  HealthBelief belief;

  for (int i = 0; i < 4; ++i) {
    model.update_missed_detection(belief, .98, false);
    EXPECT_DOUBLE_EQ(belief.probability[index(HealthState::MISSING)], 0.);
  }
  EXPECT_EQ(model.most_likely(belief), HealthState::OCCLUDED_OR_DEGRADED);
  model.update_missed_detection(belief, .98, true);

  EXPECT_EQ(model.most_likely(belief), HealthState::MISSING);
  EXPECT_GT(belief.probability[index(HealthState::MISSING)], .5);
  EXPECT_DOUBLE_EQ(belief.probability[index(HealthState::OCCLUDED_OR_DEGRADED)], 0.);
}

TEST(LandmarkHealthModel, LowProbabilityMissesFavorOcclusion) {
  LandmarkHealthModel model(test_parameters());
  HealthBelief belief;

  for (int i = 0; i < 6; ++i) model.update_missed_detection(belief, .2);

  EXPECT_EQ(model.most_likely(belief), HealthState::OCCLUDED_OR_DEGRADED);
}

TEST(LandmarkHealthModel, SharedInconsistencyFavorsRobotFault) {
  LandmarkHealthModel model(test_parameters());
  HealthBelief belief;
  for (int i = 0; i < 4; ++i) model.update(belief, {3.5, .8, .80, .30, true});
  EXPECT_EQ(model.most_likely(belief), HealthState::ROBOT_FAULT);
}

TEST(LandmarkHealthModel, RejectsMalformedParameters) {
  auto parameters = test_parameters();
  parameters.transition_matrix.pop_back();
  EXPECT_THROW(LandmarkHealthModel model(parameters), std::invalid_argument);
}

TEST(HealthEvidence, DistinguishesLocalMovementFromSharedRobotFault) {
  const HealthEvidenceThresholds thresholds{12., 15., 20., .015, .002, .05, .08726646259971647,
                                            .25, .75, 3};
  const auto moved = classify_evidence({25., 3, 0, 0., .01, .06, .01}, thresholds);
  EXPECT_TRUE(moved.target_local_displacement);
  EXPECT_FALSE(moved.shared_robot_fault);
  EXPECT_DOUBLE_EQ(moved.supported_neighbor_inconsistency, 0.);

  const auto robot_fault = classify_evidence({18., 3, 2, .8, .1, .01, .01}, thresholds);
  EXPECT_FALSE(robot_fault.target_local_displacement);
  EXPECT_TRUE(robot_fault.shared_robot_fault);
  EXPECT_DOUBLE_EQ(robot_fault.supported_neighbor_inconsistency, .8);
}

TEST(HealthEvidence, CandidateDominanceSeparatesTargetMotionFromSharedMotion) {
  const HealthEvidenceThresholds thresholds{12., 15., 20., .015, .002, .05, .15, .25, .75, 3};
  EXPECT_NEAR(candidate_movement_score({25., 3, 2, .9, .02, .20, .01}, thresholds), 4., 1e-12);
  EXPECT_TRUE(candidate_dominates_peer_motion(4., 3.2, 1.15));
  EXPECT_FALSE(candidate_dominates_peer_motion(4., 3.8, 1.15));
  EXPECT_FALSE(candidate_dominates_peer_motion(4., 0., 1.15));
  EXPECT_TRUE(candidate_dominates_peer_motion(3.5, 2.0, 1.5));
  EXPECT_FALSE(candidate_dominates_peer_motion(2.5, 2.0, 1.5));
}

TEST(HealthEvidence, CandidateTranslationSpreadMeasuresLongWindowStability) {
  const std::vector<std::array<double, 3>> stable{
      {0.100, 0.001, 0.}, {0.101, 0.001, 0.}, {0.099, 0.001, 0.}};
  EXPECT_NEAR(candidate_translation_spread(stable), .001, 1e-12);
  const std::vector<std::array<double, 3>> drifting{{0.08, 0., 0.}, {0.10, 0., 0.}, {0.12, 0., 0.}};
  EXPECT_NEAR(candidate_translation_spread(drifting), .02, 1e-12);
  EXPECT_DOUBLE_EQ(candidate_translation_spread({}), 0.);
}

TEST(HealthEvidence, AcceptsLowFractionSingleNeighborMovement) {
  const auto evidence =
      classify_evidence({25., 3, 1, .2, .02, .06, .01},
                        {12., 15., 20., .015, .002, .05, .08726646259971647, .25, .75, 3});
  EXPECT_TRUE(evidence.target_local_displacement);
  EXPECT_DOUBLE_EQ(evidence.supported_innovation, 25.);
  EXPECT_FALSE(evidence.shared_robot_fault);
}

TEST(HealthEvidence, RejectsIncoherentZeroNeighborMovement) {
  const auto evidence =
      classify_evidence({18., 3, 0, 0., .04, .06, .01},
                        {12., 15., 20., .015, .002, .05, .08726646259971647, .25, .75, 3});
  EXPECT_FALSE(evidence.target_local_displacement);
  EXPECT_FALSE(evidence.shared_robot_fault);
  EXPECT_DOUBLE_EQ(evidence.supported_innovation, 0.);
}

TEST(HealthEvidence, AcceptsStrongIncoherentZeroNeighborMovement) {
  const auto evidence =
      classify_evidence({25., 3, 0, 0., .04, .06, .01},
                        {12., 15., 20., .015, .002, .05, .08726646259971647, .25, .75, 3});
  EXPECT_TRUE(evidence.target_local_displacement);
  EXPECT_DOUBLE_EQ(evidence.supported_innovation, 25.);
}

TEST(HealthEvidence, ConsistentResidualClearsStaleNeighborFaultEvidence) {
  const auto evidence =
      classify_evidence({.5, 3, 2, .8, .02, .06, .01},
                        {12., 15., 20., .015, .002, .05, .08726646259971647, .25, .75, 3});
  EXPECT_FALSE(evidence.target_local_displacement);
  EXPECT_FALSE(evidence.shared_robot_fault);
  EXPECT_DOUBLE_EQ(evidence.supported_innovation, 0.);
  EXPECT_DOUBLE_EQ(evidence.supported_neighbor_inconsistency, 0.);
}

TEST(HealthEvidence, SeparatesPropagatedTargetInconsistencyFromGlobalFault) {
  const auto moved =
      classify_evidence({40., 8, 2, .72, .03, .06, .01},
                        {12., 15., 20., .015, .002, .05, .08726646259971647, .25, .75, 3});
  EXPECT_FALSE(moved.target_local_displacement);
  EXPECT_FALSE(moved.shared_robot_fault);

  const auto fault =
      classify_evidence({40., 8, 2, .75, .03, .06, .01},
                        {12., 15., 20., .015, .002, .05, .08726646259971647, .25, .75, 3});
  EXPECT_FALSE(fault.target_local_displacement);
  EXPECT_TRUE(fault.shared_robot_fault);
}

TEST(HealthEvidence, RequiresDistributedNeighborsForRobotFault) {
  const HealthEvidenceThresholds thresholds{12., 15., 20., .015, .002, .05, .08726646259971647,
                                            .25, .75, 3,   2};
  const auto one_neighbor = classify_evidence({40., 8, 1, .90, .03, .01, .01}, thresholds);
  EXPECT_FALSE(one_neighbor.target_local_displacement);
  EXPECT_FALSE(one_neighbor.shared_robot_fault);

  const auto distributed = classify_evidence({40., 8, 2, .90, .03, .01, .01}, thresholds);
  EXPECT_TRUE(distributed.shared_robot_fault);
}

TEST(HealthEvidence, RejectsCovarianceAmplifiedMillimetricChange) {
  const auto evidence =
      classify_evidence({80., 6, 1, .2, .01, .004, .01},
                        {12., 15., 20., .015, .002, .05, .08726646259971647, .25, .75, 3});
  EXPECT_FALSE(evidence.target_local_displacement);
  EXPECT_FALSE(evidence.shared_robot_fault);
  EXPECT_DOUBLE_EQ(evidence.supported_innovation, 0.);
}

TEST(HealthEvidence, AcceptsMaterialRotationWithoutTranslation) {
  const auto evidence =
      classify_evidence({25., 4, 0, 0., .01, .005, .10},
                        {12., 15., 20., .015, .002, .05, .08726646259971647, .25, .75, 3});
  EXPECT_TRUE(evidence.target_local_displacement);
}

TEST(HealthEvidence, StrongInnovationEscapesStaleReferencePoseBasin) {
  const HealthEvidenceThresholds thresholds{3., 5., 22., .03, .002, .035, .150, .725, .75, 3, 2};
  const DiagnosticSignals stale_fit{83., 6, 0, 0., .02, .01, .10};
  EXPECT_TRUE(classify_evidence(stale_fit, thresholds).target_local_displacement);

  auto marginal_healthy_drift = stale_fit;
  marginal_healthy_drift.innovation = 21.01;
  EXPECT_FALSE(classify_evidence(marginal_healthy_drift, thresholds).target_local_displacement);

  auto near_threshold_rotation = stale_fit;
  near_threshold_rotation.innovation = 14.;
  near_threshold_rotation.candidate_reference_rotation = .158;
  EXPECT_TRUE(classify_evidence(near_threshold_rotation, thresholds).target_local_displacement);
}

TEST(HealthStateMachine, AppliesMissTimingAndPostRepairGrace) {
  HealthStateMachine states({2., 10., 1., 2});
  states.observe(4, 5.);
  EXPECT_EQ(states.register_expected_miss(4, 6.), nullptr);
  EXPECT_EQ(states.register_expected_miss(4, 8.), nullptr);
  EXPECT_NE(states.register_expected_miss(4, 9.), nullptr);
  EXPECT_EQ(states.clear_misses(4), 2);

  states.commit_repair(4, 10.);
  EXPECT_EQ(states.register_expected_miss(4, 19.), nullptr);
  EXPECT_EQ(states.register_expected_miss(4, 21.), nullptr);
  EXPECT_NE(states.register_expected_miss(4, 22.), nullptr);
}

TEST(HealthStateMachine, ControlsProposalLifecycle) {
  HealthStateMachine states;
  states.state(2).proposal_emitted = true;
  states.allow_new_proposal(2);
  ASSERT_NE(states.find(2), nullptr);
  EXPECT_FALSE(states.find(2)->proposal_emitted);
  states.commit_repair(2, 3.);
  EXPECT_EQ(states.find(2), nullptr);
}

}  // namespace
}  // namespace robot_mapping
