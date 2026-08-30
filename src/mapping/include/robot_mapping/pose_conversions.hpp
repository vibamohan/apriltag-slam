#pragma once

// Lossless ROS Pose/Pose3 conversion plus intentional planar projection to
// Pose2 for the differential-drive robot state used by the factor graph.

#include <gtsam/geometry/Pose2.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>

#include <cmath>

#include "geometry_msgs/msg/pose.hpp"

namespace robot_mapping {

inline gtsam::Pose3 to_pose3(const geometry_msgs::msg::Pose& pose) {
  return {gtsam::Rot3::Quaternion(pose.orientation.w, pose.orientation.x, pose.orientation.y,
                                  pose.orientation.z),
          gtsam::Point3(pose.position.x, pose.position.y, pose.position.z)};
}

inline gtsam::Pose2 to_pose2(const geometry_msgs::msg::Pose& pose) {
  const double yaw = std::atan2(
      2 * (pose.orientation.w * pose.orientation.z + pose.orientation.x * pose.orientation.y),
      1 - 2 * (pose.orientation.y * pose.orientation.y + pose.orientation.z * pose.orientation.z));
  return {pose.position.x, pose.position.y, yaw};
}

inline geometry_msgs::msg::Pose to_message(const gtsam::Pose3& pose) {
  geometry_msgs::msg::Pose message;
  message.position.x = pose.x();
  message.position.y = pose.y();
  message.position.z = pose.z();
  const auto quaternion = pose.rotation().toQuaternion();
  message.orientation.w = quaternion.w();
  message.orientation.x = quaternion.x();
  message.orientation.y = quaternion.y();
  message.orientation.z = quaternion.z();
  return message;
}

}  // namespace robot_mapping
