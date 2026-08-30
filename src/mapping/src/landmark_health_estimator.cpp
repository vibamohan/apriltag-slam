#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "robot_interfaces/msg/graph_diagnostic.hpp"
#include "robot_interfaces/msg/landmark_health.hpp"
#include "robot_interfaces/msg/landmark_observation.hpp"
#include "robot_interfaces/msg/repair_proposal.hpp"
#include "robot_interfaces/msg/repair_status.hpp"
#include "robot_interfaces/msg/visibility_expectation.hpp"
#include "robot_mapping/health_evidence.hpp"
#include "robot_mapping/health_state_machine.hpp"
#include "robot_mapping/landmark_health_model.hpp"

/*
 * LINE-BY-LINE READING MAP
 * ------------------------
 * This node turns geometric diagnostics into one of five causal health states
 * and, only for a confirmed local landmark displacement, a repair proposal.
 * Constructor statements declare/validate thresholds, construct the temporal
 * model and miss state machine, then connect ROS I/O. update() rate-limits
 * evidence in simulated time, measures quality, classifies local-vs-shared
 * inconsistency, maintains causal memories, updates belief, applies geometric
 * overrides, publishes health, and possibly emits a proposal. update_miss() is
 * the separate absence path. publish_proposal() freezes the change boundary and
 * packages only post-change, anchor-supported evidence.
 *
 * No single residual may declare MOVED. The decision combines independent
 * viewpoints, candidate displacement/coherence, peer motion, temporal
 * confirmation, and probability. A confirmed movement remains latched until a
 * committed repair changes the map version, preventing optimizer adaptation
 * from making a stale epoch look healthy again.
 */

namespace robot_mapping {

static_assert(wire_value(HealthState::HEALTHY) == robot_interfaces::msg::LandmarkHealth::HEALTHY);
static_assert(wire_value(HealthState::MOVED) == robot_interfaces::msg::LandmarkHealth::MOVED);
static_assert(wire_value(HealthState::ROBOT_FAULT) ==
              robot_interfaces::msg::LandmarkHealth::ROBOT_FAULT);

class LandmarkHealthEstimator final : public rclcpp::Node {
 public:
  LandmarkHealthEstimator() : Node("landmark_health_estimator") {
    // These parameters define the causal operating envelope, not graph optimization.
    residual_threshold_ = declare_parameter<double>("residual_threshold", 3.0);
    confirmation_count_ = declare_parameter<int>("confirmation_count", 3);
    decision_probability_ = declare_parameter<double>("decision_probability", .9);
    evidence_update_period_ = declare_parameter<double>("evidence_update_period", 0.1);
    minimum_repair_observations_ = declare_parameter<int>("minimum_repair_observations", 12);
    minimum_moved_viewpoints_ = declare_parameter<int>("minimum_moved_viewpoints", 3);
    maximum_single_neighbor_candidate_dispersion_ =
        declare_parameter<double>("maximum_single_neighbor_candidate_dispersion", 0.030);
    minimum_moved_candidate_dispersion_ =
        declare_parameter<double>("minimum_moved_candidate_dispersion", 0.002);
    minimum_moved_translation_ = declare_parameter<double>("minimum_moved_translation", 0.035);
    minimum_moved_rotation_ = declare_parameter<double>("minimum_moved_rotation", 0.150);
    single_neighbor_residual_threshold_ =
        declare_parameter<double>("single_neighbor_residual_threshold", 5.0);
    incoherent_candidate_residual_threshold_ =
        declare_parameter<double>("incoherent_candidate_residual_threshold", 22.0);
    minimum_robot_fault_neighbor_inconsistency_ =
        declare_parameter<double>("minimum_robot_fault_neighbor_inconsistency", 0.75);
    minimum_robot_fault_neighbors_ = declare_parameter<int>("minimum_robot_fault_neighbors", 2);
    robot_fault_consensus_window_seconds_ =
        declare_parameter<double>("robot_fault_consensus_window_seconds", 0.2);
    candidate_dominance_ratio_ = declare_parameter<double>("candidate_dominance_ratio", 1.15);
    candidate_rotation_dominance_ratio_ =
        declare_parameter<double>("candidate_rotation_dominance_ratio", 1.50);
    candidate_peer_memory_seconds_ =
        declare_parameter<double>("candidate_peer_memory_seconds", 3.0);
    moved_latch_confirmation_count_ =
        declare_parameter<int>("moved_latch_confirmation_count", 4);
    maximum_target_local_neighbor_inconsistency_ =
        declare_parameter<double>("maximum_target_local_neighbor_inconsistency", 0.725);
    repair_boundary_moved_probability_ =
        declare_parameter<double>("repair_boundary_moved_probability", 0.10);
    minimum_repair_translation_ = declare_parameter<double>("minimum_repair_translation", 0.09);
    minimum_repair_rotation_ = declare_parameter<double>("minimum_repair_rotation", 0.15);
    maximum_unconfirmed_repair_neighbor_inconsistency_ =
        declare_parameter<double>("maximum_unconfirmed_repair_neighbor_inconsistency", 0.10);
    stable_candidate_window_ = declare_parameter<int>("stable_candidate_window", 15);
    stable_candidate_confirmation_count_ =
        declare_parameter<int>("stable_candidate_confirmation_count", 10);
    maximum_stable_candidate_spread_ =
        declare_parameter<double>("maximum_stable_candidate_spread", 0.005);
    minimum_stable_candidate_translation_ =
        declare_parameter<double>("minimum_stable_candidate_translation", 0.010);
    minimum_stable_candidate_rotation_ =
        declare_parameter<double>("minimum_stable_candidate_rotation", 0.020);
    // Fail at startup when threshold relationships would make gates unsafe.
    if (minimum_repair_observations_ < 5)
      throw std::invalid_argument("minimum_repair_observations must be at least five");
    if (minimum_moved_viewpoints_ < 2)
      throw std::invalid_argument("minimum_moved_viewpoints must be at least two");
    if (maximum_single_neighbor_candidate_dispersion_ <= 0. ||
        minimum_moved_candidate_dispersion_ < 0. || minimum_moved_translation_ <= 0. ||
        minimum_moved_rotation_ <= 0.)
      throw std::invalid_argument("maximum single-neighbor candidate dispersion must be positive");
    if (single_neighbor_residual_threshold_ <= residual_threshold_)
      throw std::invalid_argument(
          "single-neighbor residual threshold must exceed residual threshold");
    if (incoherent_candidate_residual_threshold_ <= single_neighbor_residual_threshold_)
      throw std::invalid_argument(
          "incoherent-candidate residual threshold must exceed single-neighbor threshold");
    if (minimum_robot_fault_neighbor_inconsistency_ <= 0. ||
        minimum_robot_fault_neighbor_inconsistency_ > 1.)
      throw std::invalid_argument("minimum robot-fault neighbor inconsistency must be in (0, 1]");
    if (minimum_robot_fault_neighbors_ < 2)
      throw std::invalid_argument("minimum robot-fault neighbors must be at least two");
    if (robot_fault_consensus_window_seconds_ <= 0.)
      throw std::invalid_argument("robot-fault consensus window must be positive");
    if (candidate_dominance_ratio_ <= 1.)
      throw std::invalid_argument("candidate dominance ratio must exceed one");
    if (candidate_rotation_dominance_ratio_ <= 1.)
      throw std::invalid_argument("candidate rotation dominance ratio must exceed one");
    if (candidate_peer_memory_seconds_ <= 0.)
      throw std::invalid_argument("candidate peer memory must be positive");
    if (moved_latch_confirmation_count_ < confirmation_count_)
      throw std::invalid_argument(
          "moved latch confirmation count must not be below proposal confirmation count");
    if (minimum_repair_translation_ <= 0. || minimum_repair_rotation_ <= 0.)
      throw std::invalid_argument("minimum repair pose change must be positive");
    if (maximum_unconfirmed_repair_neighbor_inconsistency_ < 0. ||
        maximum_unconfirmed_repair_neighbor_inconsistency_ >=
            maximum_target_local_neighbor_inconsistency_)
      throw std::invalid_argument(
          "unconfirmed repair neighbor inconsistency must be nonnegative and below the "
          "target-local classification threshold");
    if (stable_candidate_window_ < 3 || stable_candidate_confirmation_count_ < 2)
      throw std::invalid_argument("stable candidate window and confirmation count are too small");
    if (maximum_stable_candidate_spread_ <= 0. || minimum_stable_candidate_translation_ <= 0. ||
        minimum_stable_candidate_rotation_ <= 0.)
      throw std::invalid_argument("stable candidate geometric thresholds must be positive");
    if (maximum_target_local_neighbor_inconsistency_ < 0. ||
        maximum_target_local_neighbor_inconsistency_ >= minimum_robot_fault_neighbor_inconsistency_)
      throw std::invalid_argument(
          "maximum target-local inconsistency must be nonnegative and below robot-fault "
          "inconsistency");
    if (repair_boundary_moved_probability_ <= 0. ||
        repair_boundary_moved_probability_ >= decision_probability_)
      throw std::invalid_argument(
          "repair boundary probability must be between zero and decision probability");
    if (evidence_update_period_ <= 0.)
      throw std::invalid_argument("evidence update period must be positive");
    miss_grace_seconds_ = declare_parameter<double>("miss_grace_seconds", 2.0);
    post_repair_miss_grace_seconds_ =
        declare_parameter<double>("post_repair_miss_grace_seconds", 10.0);
    miss_update_period_ = declare_parameter<double>("miss_update_period", 1.0);
    miss_confirmation_count_ = declare_parameter<int>("miss_confirmation_count", 6);
    missing_persistence_count_ = declare_parameter<int>("missing_persistence_count", 12);
    if (miss_confirmation_count_ < 2)
      throw std::invalid_argument("miss confirmation count must be at least two");
    if (post_repair_miss_grace_seconds_ < miss_grace_seconds_)
      throw std::invalid_argument(
          "post-repair miss grace must not be shorter than ordinary miss grace");
    if (missing_persistence_count_ <= miss_confirmation_count_)
      throw std::invalid_argument("missing persistence count must exceed miss confirmation count");
    // Centralize miss timing and post-repair grace instead of duplicating timers.
    state_machine_ = HealthStateMachine({miss_grace_seconds_, post_repair_miss_grace_seconds_,
                                         miss_update_period_, miss_confirmation_count_});

    auto transitions = declare_parameter<std::vector<double>>(
        "transition_matrix", {.96, .01, .01, .01, .01, .02, .95, .01, .01, .01, .10, .01, .85,
                              .02, .02, .02, .01, .01, .94, .02, .15, .01, .01, .03, .80});
    auto means = declare_parameter<std::vector<double>>(
        "emission_feature_means", {.2,  .9, .05, .05, 1.,  3.5, .85, .10, .40, 1.,  3.5, .80, .80,
                                   .30, 1., .2,  .5,  .10, .10, 0.,  1.0, .2,  .20, .20, .4});
    auto deviations = declare_parameter<std::vector<double>>("emission_feature_stddevs",
                                                             std::vector<double>(25, .5));
    // The HMM-like model supplies temporal smoothing over five health states.
    model_ = std::make_unique<LandmarkHealthModel>(
        HealthModelParameters{std::move(transitions), std::move(means), std::move(deviations)});

    health_publisher_ =
        create_publisher<robot_interfaces::msg::LandmarkHealth>("landmark_health", 20);
    proposal_publisher_ =
        create_publisher<robot_interfaces::msg::RepairProposal>("repair_proposals", 10);
    observation_subscription_ = create_subscription<robot_interfaces::msg::LandmarkObservation>(
        "landmark_observations", 50,
        [this](const robot_interfaces::msg::LandmarkObservation::SharedPtr msg) {
          observations_[msg->observation_id] = *msg;
          state_machine_.observe(msg->id, stamp_seconds(msg->timestamp));
        });
    diagnostic_subscription_ = create_subscription<robot_interfaces::msg::GraphDiagnostic>(
        "graph_diagnostics", 50,
        [this](const robot_interfaces::msg::GraphDiagnostic::SharedPtr msg) { update(*msg); });
    visibility_subscription_ = create_subscription<robot_interfaces::msg::VisibilityExpectation>(
        "visibility_expectations", 50,
        [this](const robot_interfaces::msg::VisibilityExpectation::SharedPtr msg) {
          if (msg->observation_expected) consider_miss(*msg);
        });
    repair_subscription_ = create_subscription<robot_interfaces::msg::RepairStatus>(
        "repair_status", 10, [this](const robot_interfaces::msg::RepairStatus::SharedPtr msg) {
          if (msg->state == robot_interfaces::msg::RepairStatus::REJECTED) {
            // A proposal racing with an already committed epoch is stale, not
            // a validation failure that should be retried.
            if (msg->detail.find("landmark epoch exists") != std::string::npos) return;
            // A failed-closed validation is not permanent evidence against a
            // repair. Permit a new proposal after later observations add
            // independent fit/held-out viewpoints; the planner and transaction
            // will apply every safety gate again to the newer snapshot.
            for (const auto landmark_id : msg->affected_landmark_ids) {
              state_machine_.allow_new_proposal(landmark_id);
            }
            return;
          }
          if (msg->state != robot_interfaces::msg::RepairStatus::COMMITTED) return;
          // A committed epoch makes its repaired pose the active healthy map
          // hypothesis. Do not carry the superseded epoch's moved posterior
          // into the new map version.
          for (const auto landmark_id : msg->affected_landmark_ids) {
            state_machine_.commit_repair(landmark_id, stamp_seconds(msg->timestamp));
            consecutive_causal_displacements_.erase(landmark_id);
            confirmed_moved_.erase(landmark_id);
          }
        });
  }

 private:
  static double quality(const robot_interfaces::msg::LandmarkObservation& observation) {
    return observation_quality(observation.detection_margin, observation.projected_area);
  }

  static double detection_probability(
      const robot_interfaces::msg::VisibilityExpectation& visibility) {
    return visibility_detection_probability(visibility.predicted_projected_area,
                                            visibility.predicted_incidence_angle);
  }

  static double stamp_seconds(const builtin_interfaces::msg::Time& stamp) {
    return static_cast<double>(stamp.sec) + static_cast<double>(stamp.nanosec) * 1e-9;
  }

  void consider_miss(const robot_interfaces::msg::VisibilityExpectation& visibility) {
    // Suppress premature, duplicate, and post-repair expected misses.
    const double timestamp = stamp_seconds(visibility.timestamp);
    if (!state_machine_.register_expected_miss(visibility.landmark_id, timestamp)) return;
    update_miss(visibility);
  }

  void update(const robot_interfaces::msg::GraphDiagnostic& diagnostic) {
    // Convert ROS time once; all causal memories use simulated seconds.
    const double timestamp = stamp_seconds(diagnostic.timestamp);
    auto& state = state_machine_.state(diagnostic.landmark_id);
    const int preceding_misses = state_machine_.clear_misses(diagnostic.landmark_id);
    // Normalize HMM evidence in simulated time. Rendering and transport may
    // deliver different frame counts on different machines; repeated graph
    // snapshots inside one evidence period must not change the posterior or
    // confirmation count merely because a host is faster.
    if (state.last_evidence_update_timestamp >= 0. &&
        timestamp - state.last_evidence_update_timestamp < evidence_update_period_)
      return;
    state.last_evidence_update_timestamp = timestamp;
    // Average detector margin/area quality over joined observations.
    double observation_quality = 0.;
    std::size_t quality_count = 0;
    for (const auto& observation_id : diagnostic.observation_ids) {
      const auto observation = observations_.find(observation_id);
      if (observation == observations_.end()) continue;
      observation_quality += quality(observation->second);
      ++quality_count;
    }
    if (quality_count) observation_quality /= quality_count;
    // A landmark displacement must be supported from independent robot poses.
    // A large residual at fewer viewpoints can be induced by a different
    // landmark moving through shared optimized robot poses; treating that as
    // target-local evidence propagates one fault to otherwise healthy anchors.
    // Attribute a target-local displacement only when no other landmark is
    // A moved tag can shift shared robot poses and acquire inconsistent
    // neighbours itself. Distinguish target-local and global faults by the
    // frozen inconsistency fraction rather than neighbour count alone.
    // First causal pass: local target geometry versus distributed robot fault.
    auto evidence = classify_evidence(
        {diagnostic.innovation_mahalanobis, diagnostic.independent_viewpoint_count,
         diagnostic.inconsistent_neighbor_landmark_count,
         diagnostic.neighbor_inconsistency_fraction, diagnostic.candidate_pose_dispersion,
         diagnostic.candidate_reference_translation, diagnostic.candidate_reference_rotation},
        {residual_threshold_, single_neighbor_residual_threshold_,
         incoherent_candidate_residual_threshold_, maximum_single_neighbor_candidate_dispersion_,
         minimum_moved_candidate_dispersion_, minimum_moved_translation_, minimum_moved_rotation_,
         maximum_target_local_neighbor_inconsistency_, minimum_robot_fault_neighbor_inconsistency_,
         static_cast<std::uint32_t>(minimum_moved_viewpoints_),
         static_cast<std::uint32_t>(minimum_robot_fault_neighbors_)});
    // Never carry temporal consensus across runs or committed map versions.
    if (diagnostic.run_id != consensus_run_id_ ||
        diagnostic.map_version != consensus_map_version_) {
      recent_high_residuals_.clear();
      recent_candidate_motion_.clear();
      candidate_translation_history_.clear();
      consecutive_stable_candidates_.clear();
      consecutive_causal_displacements_.clear();
      confirmed_moved_.clear();
      consensus_run_id_ = diagnostic.run_id;
      consensus_map_version_ = diagnostic.map_version;
    }
    for (auto it = recent_high_residuals_.begin(); it != recent_high_residuals_.end();) {
      if (timestamp - it->second.timestamp > robot_fault_consensus_window_seconds_)
        it = recent_high_residuals_.erase(it);
      else
        ++it;
    }
    // Normalize motion so the target can be compared fairly with its peers.
    const auto candidate_score = candidate_movement_score(
        {diagnostic.innovation_mahalanobis, diagnostic.independent_viewpoint_count,
         diagnostic.inconsistent_neighbor_landmark_count,
         diagnostic.neighbor_inconsistency_fraction, diagnostic.candidate_pose_dispersion,
         diagnostic.candidate_reference_translation, diagnostic.candidate_reference_rotation},
        {residual_threshold_, single_neighbor_residual_threshold_,
         incoherent_candidate_residual_threshold_, maximum_single_neighbor_candidate_dispersion_,
         minimum_moved_candidate_dispersion_, minimum_moved_translation_, minimum_moved_rotation_,
         maximum_target_local_neighbor_inconsistency_, minimum_robot_fault_neighbor_inconsistency_,
         static_cast<std::uint32_t>(minimum_moved_viewpoints_),
         static_cast<std::uint32_t>(minimum_robot_fault_neighbors_)});
    for (auto it = recent_candidate_motion_.begin(); it != recent_candidate_motion_.end();) {
      if (timestamp - it->second.timestamp > candidate_peer_memory_seconds_)
        it = recent_candidate_motion_.erase(it);
      else
        ++it;
    }
    double strongest_motion_peer_score = 0.;
    for (const auto& [landmark_id, recent] : recent_candidate_motion_)
      if (landmark_id != diagnostic.landmark_id)
        strongest_motion_peer_score =
            std::max(strongest_motion_peer_score, recent.candidate_score);
    if (diagnostic.independent_viewpoint_count >=
        static_cast<std::uint32_t>(minimum_moved_viewpoints_))
      recent_candidate_motion_[diagnostic.landmark_id] = {
          timestamp, candidate_score, diagnostic.candidate_reference_rotation};
    const bool peer_motion_conflict =
        strongest_motion_peer_score >= 1. &&
        candidate_score < candidate_dominance_ratio_ * strongest_motion_peer_score;
    double strongest_peer_score = 0.;
    double strongest_peer_rotation = 0.;
    for (const auto& [landmark_id, recent] : recent_high_residuals_) {
      if (landmark_id != diagnostic.landmark_id) {
        strongest_peer_score = std::max(strongest_peer_score, recent.candidate_score);
        strongest_peer_rotation = std::max(strongest_peer_rotation, recent.candidate_rotation);
      }
    }
    if (diagnostic.innovation_mahalanobis > single_neighbor_residual_threshold_)
      recent_high_residuals_[diagnostic.landmark_id] = {timestamp, candidate_score,
                                                        diagnostic.candidate_reference_rotation};
    const bool cross_landmark_fault =
        diagnostic.innovation_mahalanobis > single_neighbor_residual_threshold_ &&
        recent_high_residuals_.size() >= static_cast<std::size_t>(minimum_robot_fault_neighbors_);
    if (cross_landmark_fault) {
      // Robot-pose faults can make several landmarks disagree concurrently
      // before graph-neighbour links exist. A target-local move affects one
      // landmark; require distinct landmark IDs inside a short simulated-time
      // window before overriding that local interpretation.
      const bool target_dominates =
          evidence.target_local_geometry &&
          (candidate_dominates_peer_motion(candidate_score, strongest_peer_score,
                                           candidate_dominance_ratio_) ||
           (diagnostic.candidate_reference_rotation >= minimum_moved_rotation_ &&
            candidate_dominates_peer_motion(
                diagnostic.candidate_reference_rotation / minimum_moved_rotation_,
                strongest_peer_rotation / minimum_moved_rotation_,
                candidate_rotation_dominance_ratio_)));
      evidence.target_local_displacement = target_dominates;
      evidence.shared_robot_fault = !target_dominates;
      evidence.supported_innovation = diagnostic.innovation_mahalanobis;
      evidence.supported_neighbor_inconsistency = target_dominates ? 0. : 1.;
    }
    if (evidence.target_local_displacement && peer_motion_conflict) {
      evidence.target_local_displacement = false;
      evidence.shared_robot_fault = cross_landmark_fault;
      evidence.supported_innovation = cross_landmark_fault ? diagnostic.innovation_mahalanobis : 0.;
      evidence.supported_neighbor_inconsistency = cross_landmark_fault ? 1. : 0.;
    }
    // Rolling spatial history catches weak but stable physical displacement.
    auto& candidate_history = candidate_translation_history_[diagnostic.landmark_id];
    candidate_history.push_back({diagnostic.candidate_landmark_pose.position.x -
                                     diagnostic.reference_landmark_pose.position.x,
                                 diagnostic.candidate_landmark_pose.position.y -
                                     diagnostic.reference_landmark_pose.position.y,
                                 diagnostic.candidate_landmark_pose.position.z -
                                     diagnostic.reference_landmark_pose.position.z});
    while (candidate_history.size() > static_cast<std::size_t>(stable_candidate_window_))
      candidate_history.pop_front();
    const std::vector<std::array<double, 3>> candidate_window(candidate_history.begin(),
                                                              candidate_history.end());
    const bool stable_local_candidate =
        candidate_window.size() == static_cast<std::size_t>(stable_candidate_window_) &&
        candidate_translation_spread(candidate_window) <= maximum_stable_candidate_spread_ &&
        diagnostic.innovation_mahalanobis > residual_threshold_ &&
        diagnostic.independent_viewpoint_count >=
            static_cast<std::uint32_t>(minimum_moved_viewpoints_) &&
        diagnostic.neighbor_inconsistency_fraction <
            maximum_unconfirmed_repair_neighbor_inconsistency_ &&
        (diagnostic.candidate_reference_translation >= minimum_stable_candidate_translation_ ||
         diagnostic.candidate_reference_rotation >= minimum_stable_candidate_rotation_) &&
        !cross_landmark_fault && !peer_motion_conflict;
    auto& stable_count = consecutive_stable_candidates_[diagnostic.landmark_id];
    stable_count = stable_local_candidate ? stable_count + 1 : 0;
    if (stable_count >= stable_candidate_confirmation_count_) {
      evidence.target_local_geometry = true;
      evidence.target_local_displacement = true;
      evidence.shared_robot_fault = false;
      evidence.supported_innovation = diagnostic.innovation_mahalanobis;
      evidence.supported_neighbor_inconsistency = 0.;
    }
    auto& causal_count = consecutive_causal_displacements_[diagnostic.landmark_id];
    causal_count = evidence.target_local_displacement && !peer_motion_conflict
                       ? causal_count + 1
                       : 0;
    // Latch physical displacement until repair installs a new epoch.
    if (causal_count >= moved_latch_confirmation_count_)
      confirmed_moved_.insert(diagnostic.landmark_id);
    if (confirmed_moved_.count(diagnostic.landmark_id)) {
      // A confirmed physical displacement remains a map fault until repair
      // advances the map version. Later graph adaptation must not relabel the
      // stale landmark as healthy merely because its residual shrinks.
      evidence.target_local_geometry = true;
      evidence.target_local_displacement = true;
      evidence.shared_robot_fault = false;
      evidence.supported_innovation =
          std::max(diagnostic.innovation_mahalanobis, residual_threshold_ + 1.);
      evidence.supported_neighbor_inconsistency = 0.;
    }
    // One displaced landmark must not manufacture distributed robot-fault
    // evidence on every healthy anchor. Robot-fault evidence requires at least
    // two distinct inconsistent neighbors, not repeated observations of one.
    // Direct, quality-supported re-observation with a consistent residual is
    // positive recovery evidence after an absence episode. Reset the sticky
    // missing/degraded posterior before the ordinary HMM update. A displaced
    // landmark cannot enter this path because its residual is high.
    if (preceding_misses >= miss_confirmation_count_ &&
        diagnostic.innovation_mahalanobis <= residual_threshold_ && observation_quality >= 0.5) {
      state.belief = HealthBelief{};
      state.consecutive_moved = 0;
      state.proposal_emitted = false;
    }
    const auto previous_state = LandmarkHealthModel::most_likely(state.belief);
    // Feed bounded/log-scaled causal features into the temporal model.
    model_->update(state.belief, {std::log1p(std::max(0., evidence.supported_innovation)),
                                  observation_quality, evidence.supported_neighbor_inconsistency,
                                  diagnostic.candidate_pose_dispersion, true});
    const bool post_fault_incoherent_candidate =
        previous_state == HealthState::ROBOT_FAULT && evidence.target_local_displacement &&
        diagnostic.candidate_pose_dispersion > maximum_single_neighbor_candidate_dispersion_;
    if (evidence.target_local_displacement && !post_fault_incoherent_candidate) {
      // The causal gate is stronger evidence than the fitted Gaussian
      // emission: it requires a high residual, multiple independent views,
      // coherent candidate poses, and sub-global neighbour inconsistency. Encoding
      // that conclusion explicitly prevents sparse occlusion emissions from
      // absorbing a genuine displacement and starving the repair planner.
      state.belief.probability = {0.0225, 0.91, 0.0225, 0.0225, 0.0225};
    } else if (evidence.shared_robot_fault || post_fault_incoherent_candidate) {
      // Shared geometric inconsistency is categorical causal evidence: never
      // reinterpret it as a target-local landmark move. Retain a small tail
      // for recovery while crossing the publication decision boundary.
      state.belief.probability = {0.0225, 0.0225, 0.91, 0.0225, 0.0225};
    } else if ((previous_state == HealthState::HEALTHY ||
                previous_state == HealthState::ROBOT_FAULT) &&
               diagnostic.innovation_mahalanobis <= residual_threshold_ &&
               observation_quality >= 0.5) {
      // A directly observed, geometrically consistent landmark is positive
      // recovery evidence.  Clear sticky absence/robot-fault posteriors on
      // healthy anchors. Preserve an explicit absence state until its existing
      // persistence/re-observation recovery path resolves it. A truly
      // displaced target immediately re-enters MOVED
      // when the multi-view causal gate is present; requiring consecutive
      // causal samples below prevents a single propagated residual from
      // becoming a sustained healthy-anchor alarm.
      state.belief.probability = {0.91, 0.0225, 0.0225, 0.0225, 0.0225};
    }
    ++state.observation_count;
    // Proposal confirmation counts only high-probability MOVED updates.
    state.consecutive_moved =
        state.belief.probability[index(HealthState::MOVED)] > decision_probability_
            ? state.consecutive_moved + 1
            : 0;

    if (LandmarkHealthModel::most_likely(state.belief) == HealthState::HEALTHY) {
      state.last_healthy_moved_probability = state.belief.probability[index(HealthState::MOVED)];
      // Freeze the epoch boundary as soon as moved belief begins to rise,
      // even while HEALTHY is still the most likely state.  Advancing the
      // boundary during confirmation discards the earliest post-change views
      // and can starve an otherwise supported repair proposal.
      if (state.last_healthy_moved_probability < repair_boundary_moved_probability_)
        state.last_healthy_timestamp = timestamp;
    }

    publish_health(diagnostic, state);
    const bool repair_causal_support =
        diagnostic.neighbor_inconsistency_fraction <
            maximum_unconfirmed_repair_neighbor_inconsistency_ ||
        (evidence.target_local_displacement && diagnostic.neighbor_inconsistency_fraction >=
                                                   maximum_target_local_neighbor_inconsistency_);
    if (state.consecutive_moved >= confirmation_count_ && !state.proposal_emitted &&
        evidence.target_local_displacement && repair_causal_support) {
      state.proposal_emitted = publish_proposal(diagnostic, state);
    }
    if (LandmarkHealthModel::most_likely(state.belief) == HealthState::HEALTHY)
      state.proposal_emitted = false;
  }

  void update_miss(const robot_interfaces::msg::VisibilityExpectation& visibility) {
    // Short absence means occluded/degraded; persistent absence becomes missing.
    auto& state = state_machine_.state(visibility.landmark_id);
    const double p_detect = detection_probability(visibility);
    const bool persistent_missing = state.consecutive_misses >= missing_persistence_count_;
    model_->update_missed_detection(state.belief, p_detect, persistent_missing);
    ++state.observation_count;

    robot_interfaces::msg::LandmarkHealth message;
    message.schema_version = 2;
    message.run_id = visibility.run_id;
    message.id = visibility.landmark_id;
    fill_belief(message, state);
    message.detection_probability = p_detect;
    message.transition_reason = persistent_missing ? "persistent expected landmark absence"
                                                   : "repeated expected visibility miss";
    message.dominant_evidence = {"visibility_miss_count=" +
                                 std::to_string(state.consecutive_misses)};
    message.map_version = visibility.map_version;
    message.timestamp = visibility.timestamp;
    health_publisher_->publish(message);
  }

  void publish_health(const robot_interfaces::msg::GraphDiagnostic& diagnostic,
                      const LandmarkHealthState& state) {
    robot_interfaces::msg::LandmarkHealth message;
    message.schema_version = 2;
    message.run_id = diagnostic.run_id;
    message.id = diagnostic.landmark_id;
    fill_belief(message, state);
    message.detection_probability = 1.;
    message.independent_viewpoint_count = diagnostic.independent_viewpoint_count;
    message.transition_reason = diagnostic.innovation_mahalanobis > residual_threshold_
                                    ? "pose residual is high"
                                    : "pose residual is consistent";
    message.source_snapshot_id = diagnostic.snapshot_id;
    message.map_version = diagnostic.map_version;
    message.timestamp = diagnostic.timestamp;
    health_publisher_->publish(message);
  }

  void fill_belief(robot_interfaces::msg::LandmarkHealth& message,
                   const LandmarkHealthState& state) const {
    // Publish both the winning label and full posterior for evaluation.
    message.state = wire_value(LandmarkHealthModel::most_likely(state.belief));
    message.state_probabilities = state.belief.probability;
    message.health_probability = state.belief.probability[index(HealthState::HEALTHY)];
    message.entropy = LandmarkHealthModel::entropy(state.belief);
    message.observation_count = state.observation_count;
  }

  bool publish_proposal(const robot_interfaces::msg::GraphDiagnostic& diagnostic,
                        const LandmarkHealthState& state) {
    // Diagnosis may notice small motion, but mutation requires a larger effect.
    if (diagnostic.candidate_reference_translation < minimum_repair_translation_ &&
        diagnostic.candidate_reference_rotation < minimum_repair_rotation_)
      return false;
    std::unordered_map<std::string, std::uint64_t> observation_pose_indices;
    const auto observation_pose_count = std::min(diagnostic.observation_ids.size(),
                                                 diagnostic.observation_robot_pose_indices.size());
    for (std::size_t i = 0; i < observation_pose_count; ++i)
      observation_pose_indices.emplace(diagnostic.observation_ids[i],
                                       diagnostic.observation_robot_pose_indices[i]);

    std::vector<std::string> post_change_observation_ids;
    std::unordered_set<std::uint64_t> post_change_pose_indices;
    // The final healthy-labeled observation is the conservative online change
    // boundary: include it so the one-sample classification latency does not
    // leave the first displaced observation attached to the historical epoch.
    // Every subsequent target observation belongs to the new epoch, not only
    // observations whose individual residual crossed the detector threshold.
    // Freeze the last credible healthy instant as the epoch boundary.
    const double epoch_start_timestamp = state.last_healthy_timestamp;
    const std::unordered_set<std::string> high_residual_observation_ids(
        diagnostic.candidate_observation_ids.begin(), diagnostic.candidate_observation_ids.end());
    for (const auto& observation_id : diagnostic.observation_ids) {
      const auto observation = observations_.find(observation_id);
      if (observation == observations_.end()) continue;
      const double observation_timestamp = stamp_seconds(observation->second.timestamp);
      const bool high_residual_boundary_observation =
          std::abs(observation_timestamp - epoch_start_timestamp) < 1e-6 &&
          high_residual_observation_ids.count(observation_id) != 0 &&
          state.last_healthy_moved_probability >= repair_boundary_moved_probability_;
      if (observation_timestamp <= epoch_start_timestamp && !high_residual_boundary_observation)
        continue;
      post_change_observation_ids.push_back(observation_id);
      const auto pose = observation_pose_indices.find(observation_id);
      if (pose != observation_pose_indices.end()) post_change_pose_indices.insert(pose->second);
    }

    // The planner reserves three approximately evenly spaced chronological
    // observations and keeps at least five for fitting. It still fails closed
    // if the corresponding poses are not distinct.
    if (post_change_observation_ids.size() < static_cast<std::size_t>(minimum_repair_observations_))
      return false;
    robot_interfaces::msg::RepairProposal proposal;
    proposal.schema_version = 3;
    proposal.run_id = diagnostic.run_id;
    proposal.proposal_id =
        std::to_string(diagnostic.snapshot_id) + "_" + std::to_string(diagnostic.landmark_id);
    proposal.landmark_id = diagnostic.landmark_id;
    proposal.proposed_epoch = 1;
    // Retained on the wire for schema compatibility. Runtime repair now has
    // one unambiguous implementation rather than selectable policies.
    proposal.region_policy = "connected_poses";
    proposal.repair_strategy = "new_landmark_epoch";
    proposal.old_pose = diagnostic.reference_landmark_pose;
    proposal.proposed_pose = diagnostic.candidate_landmark_pose;
    proposal.observation_ids = std::move(post_change_observation_ids);
    proposal.affected_factor_ids = diagnostic.factor_ids;
    proposal.adjustable_robot_pose_indices.assign(post_change_pose_indices.begin(),
                                                  post_change_pose_indices.end());
    // Only probabilistically healthy landmarks may anchor a repair. The
    // backend has already required their observations to be low-residual and
    // co-located at one of the target's affected robot poses.
    std::unordered_set<int> healthy_anchors;
    for (std::size_t i = 0; i < diagnostic.covisible_landmark_ids.size(); ++i) {
      const auto id = diagnostic.covisible_landmark_ids[i];
      const auto* anchor = state_machine_.find(id);
      if (anchor && LandmarkHealthModel::most_likely(anchor->belief) == HealthState::HEALTHY &&
          i < diagnostic.covisible_landmark_reference_poses.size()) {
        proposal.anchor_landmark_ids.push_back(id);
        proposal.anchor_landmark_reference_poses.push_back(
            diagnostic.covisible_landmark_reference_poses[i]);
        healthy_anchors.insert(id);
      }
    }
    std::unordered_set<std::uint64_t> healthy_anchor_viewpoints;
    const auto pair_count = std::min(diagnostic.anchor_observation_landmark_ids.size(),
                                     diagnostic.anchor_observation_pose_indices.size());
    for (std::size_t i = 0; i < pair_count; ++i)
      if (healthy_anchors.count(diagnostic.anchor_observation_landmark_ids[i]))
        healthy_anchor_viewpoints.insert(diagnostic.anchor_observation_pose_indices[i]);
    proposal.anchor_supported_viewpoint_count = healthy_anchor_viewpoints.size();
    proposal.source_snapshot_id = diagnostic.snapshot_id;
    proposal.source_map_version = diagnostic.map_version;
    proposal.timestamp = diagnostic.timestamp;
    // Unsupported geometry is deliberately never sent to the repair planner.
    if (proposal.anchor_landmark_ids.size() < 2 || proposal.anchor_supported_viewpoint_count < 3)
      return false;
    proposal_publisher_->publish(proposal);
    return true;
  }

  double residual_threshold_{};
  int confirmation_count_{};
  int minimum_robot_fault_neighbors_{};
  int minimum_repair_observations_{}, miss_confirmation_count_{}, missing_persistence_count_{};
  int stable_candidate_window_{}, stable_candidate_confirmation_count_{};
  int moved_latch_confirmation_count_{};
  int minimum_moved_viewpoints_{};
  double decision_probability_{}, repair_boundary_moved_probability_{};
  double evidence_update_period_{};
  double maximum_single_neighbor_candidate_dispersion_{};
  double minimum_moved_candidate_dispersion_{};
  double minimum_moved_translation_{}, minimum_moved_rotation_{};
  double minimum_repair_translation_{}, minimum_repair_rotation_{};
  double maximum_unconfirmed_repair_neighbor_inconsistency_{};
  double maximum_stable_candidate_spread_{};
  double minimum_stable_candidate_translation_{}, minimum_stable_candidate_rotation_{};
  double maximum_target_local_neighbor_inconsistency_{};
  double minimum_robot_fault_neighbor_inconsistency_{};
  double single_neighbor_residual_threshold_{};
  double incoherent_candidate_residual_threshold_{};
  double robot_fault_consensus_window_seconds_{};
  double candidate_dominance_ratio_{}, candidate_rotation_dominance_ratio_{};
  double candidate_peer_memory_seconds_{};
  double miss_grace_seconds_{}, post_repair_miss_grace_seconds_{}, miss_update_period_{};
  std::unique_ptr<LandmarkHealthModel> model_;
  HealthStateMachine state_machine_;
  std::unordered_map<std::string, robot_interfaces::msg::LandmarkObservation> observations_;
  struct RecentCandidateEvidence {
    double timestamp{};
    double candidate_score{};
    double candidate_rotation{};
  };
  std::unordered_map<int, RecentCandidateEvidence> recent_high_residuals_;
  std::unordered_map<int, RecentCandidateEvidence> recent_candidate_motion_;
  std::unordered_map<int, std::deque<std::array<double, 3>>> candidate_translation_history_;
  std::unordered_map<int, int> consecutive_stable_candidates_;
  std::unordered_map<int, int> consecutive_causal_displacements_;
  std::unordered_set<int> confirmed_moved_;
  std::string consensus_run_id_;
  std::uint64_t consensus_map_version_{};
  rclcpp::Publisher<robot_interfaces::msg::LandmarkHealth>::SharedPtr health_publisher_;
  rclcpp::Publisher<robot_interfaces::msg::RepairProposal>::SharedPtr proposal_publisher_;
  rclcpp::Subscription<robot_interfaces::msg::LandmarkObservation>::SharedPtr
      observation_subscription_;
  rclcpp::Subscription<robot_interfaces::msg::GraphDiagnostic>::SharedPtr diagnostic_subscription_;
  rclcpp::Subscription<robot_interfaces::msg::VisibilityExpectation>::SharedPtr
      visibility_subscription_;
  rclcpp::Subscription<robot_interfaces::msg::RepairStatus>::SharedPtr repair_subscription_;
};

}  // namespace robot_mapping

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<robot_mapping::LandmarkHealthEstimator>());
  rclcpp::shutdown();
  return 0;
}
