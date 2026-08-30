#include "robot_mapping/graph_update_coordinator.hpp"

/* Minimal trajectory builder. The first odometry sample anchors x0; each later
 * sample contributes a relative between-factor and becomes the active pose used
 * to initialize tag observations and predict camera geometry. */

#include <gtsam/geometry/Rot3.h>

namespace robot_mapping {

void GraphUpdateCoordinator::add_odometry(GtsamBackend& backend, const gtsam::Pose2& pose) {
  if (!initialized_) {
    // Tight prior removes global gauge freedom at the experiment's starting pose.
    backend.add_pose_prior(0, pose, {1e-4, 1e-4, 1e-4});
    pose_index_ = 0;
  } else {
    ++pose_index_;
    backend.add_odometry(pose_index_ - 1, pose_index_, pose_.between(pose), pose, {.03, .03, .02});
  }
  pose_ = pose;
  initialized_ = true;
}

gtsam::Pose3 GraphUpdateCoordinator::map_base_pose() const {
  return {gtsam::Rot3::Rz(pose_.theta()), gtsam::Point3(pose_.x(), pose_.y(), 0.)};
}

}  // namespace robot_mapping
