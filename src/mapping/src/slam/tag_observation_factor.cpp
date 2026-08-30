#include "robot_mapping/tag_observation_factor.hpp"

/* Relative-pose factor joining a planar robot state to a full 3-D tag pose.
 * The predicted camera/tag transform is compared on SE(3), then GTSAM's native
 * rotation/translation tangent is reordered to the project's frozen
 * translation/rotation covariance convention. Jacobians are numerical. */

#include <gtsam/base/numericalDerivative.h>

#include <functional>

namespace robot_mapping {
namespace {

gtsam::Pose3 lift_planar_pose(const gtsam::Pose2& pose) {
  // Embed x/y/yaw in SE(3) with zero z, roll, and pitch.
  return gtsam::Pose3(gtsam::Rot3::Rz(pose.theta()), gtsam::Point3(pose.x(), pose.y(), 0.0));
}

gtsam::Vector6 translation_rotation_order(const gtsam::Vector6& gtsam_log) {
  gtsam::Vector6 result;
  // GTSAM Pose3 tangent order is rotation then translation.
  result << gtsam_log.tail<3>(), gtsam_log.head<3>();
  return result;
}

}  // namespace

TagObservationFactor::TagObservationFactor(gtsam::Key robot_key, gtsam::Key landmark_key,
                                           const gtsam::Pose3& measured_camera_tag,
                                           const gtsam::Pose3& base_camera,
                                           const gtsam::SharedNoiseModel& noise)
    : Base(noise, robot_key, landmark_key),
      measured_camera_tag_(measured_camera_tag),
      base_camera_(base_camera) {}

gtsam::Vector6 TagObservationFactor::residual(const gtsam::Pose2& map_base,
                                              const gtsam::Pose3& map_tag) const {
  const gtsam::Pose3 map_camera = lift_planar_pose(map_base).compose(base_camera_);
  const gtsam::Pose3 predicted_camera_tag = map_camera.between(map_tag);
  const gtsam::Pose3 measurement_to_prediction =
      measured_camera_tag_.inverse().compose(predicted_camera_tag);
  return translation_rotation_order(gtsam::Pose3::Logmap(measurement_to_prediction));
}

gtsam::Vector TagObservationFactor::evaluateError(const gtsam::Pose2& map_base,
                                                  const gtsam::Pose3& map_tag,
                                                  gtsam::OptionalMatrixType H_robot,
                                                  gtsam::OptionalMatrixType H_landmark) const {
  const std::function<gtsam::Vector6(const gtsam::Pose2&, const gtsam::Pose3&)> function =
      [this](const auto& robot, const auto& landmark) { return residual(robot, landmark); };
  if (H_robot) {
    *H_robot = gtsam::numericalDerivative21<gtsam::Vector6, gtsam::Pose2, gtsam::Pose3>(
        function, map_base, map_tag);
  }
  if (H_landmark) {
    *H_landmark = gtsam::numericalDerivative22<gtsam::Vector6, gtsam::Pose2, gtsam::Pose3>(
        function, map_base, map_tag);
  }
  return residual(map_base, map_tag);
}

}  // namespace robot_mapping
