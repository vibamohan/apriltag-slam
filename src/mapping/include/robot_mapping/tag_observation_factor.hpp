#pragma once

// SE(2)-robot to SE(3)-landmark factor for a measured camera-to-tag transform;
// exposes the frozen translation-then-rotation residual convention.

#include <gtsam/geometry/Pose2.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactor.h>

namespace robot_mapping {

// Relates a planar map->base robot state to a full SE(3) map->tag state.
// Residual ordering follows the frozen project convention:
// [tx, ty, tz, rx, ry, rz].
class TagObservationFactor final : public gtsam::NoiseModelFactor2<gtsam::Pose2, gtsam::Pose3> {
 public:
  using Base = gtsam::NoiseModelFactor2<gtsam::Pose2, gtsam::Pose3>;

  TagObservationFactor(gtsam::Key robot_key, gtsam::Key landmark_key,
                       const gtsam::Pose3& measured_camera_tag, const gtsam::Pose3& base_camera,
                       const gtsam::SharedNoiseModel& noise);

  gtsam::Vector evaluateError(const gtsam::Pose2& map_base, const gtsam::Pose3& map_tag,
                              gtsam::OptionalMatrixType H_robot,
                              gtsam::OptionalMatrixType H_landmark) const override;

  const gtsam::Pose3& measurement() const { return measured_camera_tag_; }
  const gtsam::Pose3& base_camera() const { return base_camera_; }

 private:
  gtsam::Vector6 residual(const gtsam::Pose2& map_base, const gtsam::Pose3& map_tag) const;

  gtsam::Pose3 measured_camera_tag_;
  gtsam::Pose3 base_camera_;
};

}  // namespace robot_mapping
