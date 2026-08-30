#pragma once

// Converts absolute incoming odometry samples into an initial graph prior and
// a sequence of relative Pose2 factors while tracking the active pose index.

#include <gtsam/geometry/Pose2.h>
#include <gtsam/geometry/Pose3.h>

#include <cstdint>

#include "robot_mapping/gtsam_backend.hpp"

namespace robot_mapping {

class GraphUpdateCoordinator {
 public:
  void add_odometry(GtsamBackend& backend, const gtsam::Pose2& pose);
  bool initialized() const { return initialized_; }
  std::uint64_t pose_index() const { return pose_index_; }
  const gtsam::Pose2& pose() const { return pose_; }
  gtsam::Pose3 map_base_pose() const;

 private:
  gtsam::Pose2 pose_;
  std::uint64_t pose_index_{};
  bool initialized_{};
};

}  // namespace robot_mapping
