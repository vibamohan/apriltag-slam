#include "robot_mapping/repair_observation_selection.hpp"

/* Deterministic train/validation partitioning. Requested target observations
 * are sorted chronologically, restricted to anchor-supported timestamps when
 * possible, and sampled across time subject to pose-separation gates. Selected
 * IDs are then removed from the fit request to prevent validation leakage. */

#include <algorithm>
#include <cmath>
#include <unordered_set>
#include <vector>

namespace robot_mapping {

RepairObservationSelection select_repair_observations(const GraphSnapshot& snapshot,
                                                      const RepairPlanRequest& request,
                                                      std::size_t minimum_held_out_viewpoints,
                                                      double minimum_viewpoint_translation,
                                                      double minimum_viewpoint_rotation) {
  std::unordered_set<std::string> requested(request.observation_ids.begin(),
                                            request.observation_ids.end());
  std::vector<const ObservationFactorRecord*> ordered;
  for (const auto& record : snapshot.observations)
    if (record.landmark_id == request.landmark_id && requested.count(record.observation_id))
      ordered.push_back(&record);
  // Timestamp-first order makes holdout selection reproducible across containers.
  std::sort(ordered.begin(), ordered.end(), [](const auto* first, const auto* second) {
    if (first->timestamp_nanoseconds != second->timestamp_nanoseconds)
      return first->timestamp_nanoseconds < second->timestamp_nanoseconds;
    return first->pose_index < second->pose_index;
  });

  const std::unordered_set<int> anchors(request.anchor_landmark_ids.begin(),
                                        request.anchor_landmark_ids.end());
  std::unordered_set<std::int64_t> anchor_timestamps;
  for (const auto& record : snapshot.observations)
    if (anchors.count(static_cast<int>(record.landmark_id)))
      anchor_timestamps.insert(record.timestamp_nanoseconds);
  std::vector<const ObservationFactorRecord*> held_out_candidates;
  for (const auto* record : ordered)
    if (anchor_timestamps.count(record->timestamp_nanoseconds))
      held_out_candidates.push_back(record);
  if (anchors.empty()) held_out_candidates = ordered;

  RepairObservationSelection selection{request, {}, {}};
  if (held_out_candidates.size() >= minimum_held_out_viewpoints) {
    for (std::size_t held_out = 1; held_out <= minimum_held_out_viewpoints; ++held_out) {
      const std::size_t center =
          held_out * held_out_candidates.size() / (minimum_held_out_viewpoints + 1);
      for (std::size_t offset = 0; offset < held_out_candidates.size(); ++offset) {
        const auto* record =
            held_out_candidates[(center + offset) % held_out_candidates.size()];
        if (selection.held_out_viewpoints.count(record->pose_index)) continue;
        const auto pose =
            snapshot.values.at<gtsam::Pose2>(GtsamBackend::pose_key(record->pose_index));
        bool separated = true;
        for (const auto selected_index : selection.held_out_viewpoints) {
          const auto selected_pose =
              snapshot.values.at<gtsam::Pose2>(GtsamBackend::pose_key(selected_index));
          const auto delta = selected_pose.between(pose);
          if (std::hypot(delta.x(), delta.y()) < minimum_viewpoint_translation &&
              std::abs(delta.theta()) < minimum_viewpoint_rotation) {
            separated = false;
            break;
          }
        }
        if (!separated) continue;
        selection.held_out_viewpoints.insert(record->pose_index);
        selection.held_out_ids.insert(record->observation_id);
        break;
      }
    }
  }
  selection.fit_request.observation_ids.erase(
      std::remove_if(selection.fit_request.observation_ids.begin(),
                     selection.fit_request.observation_ids.end(),
                     [&selection](const auto& id) { return selection.held_out_ids.count(id); }),
      selection.fit_request.observation_ids.end());
  return selection;
}

}  // namespace robot_mapping
