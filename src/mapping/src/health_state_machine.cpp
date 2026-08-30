#include "robot_mapping/health_state_machine.hpp"

/* Timing/lifecycle companion to the probabilistic model. It records real
 * observations, rate-limits expected misses, applies ordinary and post-repair
 * grace, and ensures at most one live proposal per landmark diagnosis. */

#include <stdexcept>

namespace robot_mapping {

HealthStateMachine::HealthStateMachine(MissPolicy policy) : policy_(policy) {
  if (policy_.confirmation_count < 2 || policy_.grace_seconds < 0. ||
      policy_.post_repair_grace_seconds < policy_.grace_seconds || policy_.update_period <= 0.)
    throw std::invalid_argument("invalid landmark miss policy");
}

LandmarkHealthState& HealthStateMachine::state(int landmark_id) { return states_[landmark_id]; }

const LandmarkHealthState* HealthStateMachine::find(int landmark_id) const {
  const auto found = states_.find(landmark_id);
  return found == states_.end() ? nullptr : &found->second;
}

void HealthStateMachine::observe(int landmark_id, double timestamp) {
  last_observation_time_[landmark_id] = timestamp;
  const auto grace = post_repair_grace_start_.find(landmark_id);
  if (grace != post_repair_grace_start_.end() && timestamp > grace->second)
    post_repair_grace_start_.erase(grace);
}

LandmarkHealthState* HealthStateMachine::register_expected_miss(int landmark_id, double timestamp) {
  // Return nullptr for suppressed misses and a state only after confirmation.
  const auto repair_grace = post_repair_grace_start_.find(landmark_id);
  if (repair_grace != post_repair_grace_start_.end()) {
    if (timestamp - repair_grace->second <= policy_.post_repair_grace_seconds) return nullptr;
    post_repair_grace_start_.erase(repair_grace);
  }
  const auto observation = last_observation_time_.find(landmark_id);
  if (observation != last_observation_time_.end() &&
      timestamp - observation->second <= policy_.grace_seconds)
    return nullptr;
  const auto update = last_miss_update_time_.find(landmark_id);
  if (update != last_miss_update_time_.end() && timestamp - update->second < policy_.update_period)
    return nullptr;
  last_miss_update_time_[landmark_id] = timestamp;
  auto& current = states_[landmark_id];
  return ++current.consecutive_misses >= policy_.confirmation_count ? &current : nullptr;
}

int HealthStateMachine::clear_misses(int landmark_id) {
  auto& current = states_[landmark_id];
  const int previous = current.consecutive_misses;
  current.consecutive_misses = 0;
  return previous;
}

void HealthStateMachine::allow_new_proposal(int landmark_id) {
  const auto found = states_.find(landmark_id);
  if (found != states_.end()) found->second.proposal_emitted = false;
}

void HealthStateMachine::commit_repair(int landmark_id, double timestamp) {
  states_.erase(landmark_id);
  last_miss_update_time_.erase(landmark_id);
  post_repair_grace_start_[landmark_id] = timestamp;
}

}  // namespace robot_mapping
