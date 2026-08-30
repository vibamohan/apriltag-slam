#pragma once

// Per-landmark temporal bookkeeping around probabilistic belief: confirmation,
// expected misses, proposal lifecycle, and ordinary/post-repair grace periods.

#include <cstdint>
#include <unordered_map>

#include "robot_mapping/landmark_health_model.hpp"

namespace robot_mapping {

struct LandmarkHealthState {
  HealthBelief belief;
  std::uint32_t observation_count{};
  int consecutive_moved{};
  int consecutive_misses{};
  bool proposal_emitted{};
  double last_healthy_timestamp{};
  double last_healthy_moved_probability{};
  double last_evidence_update_timestamp{-1.};
};

struct MissPolicy {
  double grace_seconds{2.};
  double post_repair_grace_seconds{10.};
  double update_period{1.};
  int confirmation_count{6};
};

class HealthStateMachine {
 public:
  explicit HealthStateMachine(MissPolicy policy = {});
  LandmarkHealthState& state(int landmark_id);
  const LandmarkHealthState* find(int landmark_id) const;
  void observe(int landmark_id, double timestamp);
  LandmarkHealthState* register_expected_miss(int landmark_id, double timestamp);
  int clear_misses(int landmark_id);
  void allow_new_proposal(int landmark_id);
  void commit_repair(int landmark_id, double timestamp);

 private:
  MissPolicy policy_;
  std::unordered_map<int, LandmarkHealthState> states_;
  std::unordered_map<int, double> last_observation_time_;
  std::unordered_map<int, double> last_miss_update_time_;
  std::unordered_map<int, double> post_repair_grace_start_;
};

}  // namespace robot_mapping
