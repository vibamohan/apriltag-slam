#include "robot_mapping/tag_corner_factor.hpp"

/* Four-corner pixel reprojection factor. It composes map/base, calibrated
 * base/camera, and a shared camera correction; transforms fixed tag-frame
 * corners into the optical frame; applies radial/tangential distortion; and
 * returns eight pixel residuals with numerical SE(2)/SE(3) Jacobians. */

#include <gtsam/base/numericalDerivative.h>

#include <functional>

namespace robot_mapping {

TagCornerFactor::TagCornerFactor(gtsam::Key robot_key, gtsam::Key landmark_key,
                                 gtsam::Key correction_key, const gtsam::Pose3& base_camera,
                                 const std::array<double, 8>& corners,
                                 const std::array<double, 9>& camera_matrix,
                                 const std::array<double, 5>& distortion, double tag_size,
                                 const gtsam::SharedNoiseModel& noise)
    : Base(noise, robot_key, landmark_key, correction_key),
      base_camera_(base_camera),
      corners_(corners),
      camera_matrix_(camera_matrix),
      distortion_(distortion),
      tag_size_(tag_size) {}

gtsam::Vector8 TagCornerFactor::residual(const gtsam::Pose2& robot, const gtsam::Pose3& tag,
                                         const gtsam::Pose3& correction) const {
  const gtsam::Pose3 map_base(gtsam::Rot3::Rz(robot.theta()),
                              gtsam::Point3(robot.x(), robot.y(), 0.));
  // Correction is composed after the fixed URDF/calibrated camera transform.
  const auto map_camera = map_base.compose(base_camera_).compose(correction);
  const double h = tag_size_ * .5;
  const std::array<gtsam::Point3, 4> tag_corners{gtsam::Point3(-h, h, 0), gtsam::Point3(h, h, 0),
                                                 gtsam::Point3(h, -h, 0), gtsam::Point3(-h, -h, 0)};
  gtsam::Vector8 error;
  for (std::size_t i = 0; i < tag_corners.size(); ++i) {
    const auto p = map_camera.transformTo(tag.transformFrom(tag_corners[i]));
    // A point behind the optical plane is not a valid projection. A large,
    // finite residual keeps nonlinear optimization deterministic while making
    // validation fail closed.
    if (!std::isfinite(p.z()) || p.z() <= 1e-6) {
      error[2 * i] = 1e6;
      error[2 * i + 1] = 1e6;
      continue;
    }
    const double z = p.z();
    const double x = p.x() / z, y = p.y() / z;
    const double r2 = x * x + y * y, radial = 1. + distortion_[0] * r2 + distortion_[1] * r2 * r2 +
                                              distortion_[4] * r2 * r2 * r2;
    const double xd = x * radial + 2. * distortion_[2] * x * y + distortion_[3] * (r2 + 2. * x * x);
    const double yd = y * radial + distortion_[2] * (r2 + 2. * y * y) + 2. * distortion_[3] * x * y;
    error[2 * i] =
        camera_matrix_[0] * xd + camera_matrix_[1] * yd + camera_matrix_[2] - corners_[2 * i];
    error[2 * i + 1] = camera_matrix_[4] * yd + camera_matrix_[5] - corners_[2 * i + 1];
  }
  return error;
}

gtsam::Vector TagCornerFactor::evaluateError(const gtsam::Pose2& robot, const gtsam::Pose3& tag,
                                             const gtsam::Pose3& correction,
                                             gtsam::OptionalMatrixType H_robot,
                                             gtsam::OptionalMatrixType H_landmark,
                                             gtsam::OptionalMatrixType H_correction) const {
  const std::function<gtsam::Vector8(const gtsam::Pose2&, const gtsam::Pose3&, const gtsam::Pose3&)>
      f = [this](const auto& r, const auto& t, const auto& c) { return residual(r, t, c); };
  if (H_robot)
    *H_robot =
        gtsam::numericalDerivative31<gtsam::Vector8, gtsam::Pose2, gtsam::Pose3, gtsam::Pose3>(
            f, robot, tag, correction);
  if (H_landmark)
    *H_landmark =
        gtsam::numericalDerivative32<gtsam::Vector8, gtsam::Pose2, gtsam::Pose3, gtsam::Pose3>(
            f, robot, tag, correction);
  if (H_correction)
    *H_correction =
        gtsam::numericalDerivative33<gtsam::Vector8, gtsam::Pose2, gtsam::Pose3, gtsam::Pose3>(
            f, robot, tag, correction);
  return residual(robot, tag, correction);
}

}  // namespace robot_mapping
