#pragma once

// Pixel-domain four-corner factor used for competing causal hypotheses and
// held-out validation, including calibrated radial/tangential distortion.

#include <gtsam/geometry/Pose2.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactor.h>

#include <array>

namespace robot_mapping {

// Four-corner reprojection factor. The third variable is a shared correction
// composed onto the calibrated base->camera transform. Corner indices map to
// tag-frame points [(-h,+h), (+h,+h), (+h,-h), (-h,-h)].
class TagCornerFactor final
    : public gtsam::NoiseModelFactor3<gtsam::Pose2, gtsam::Pose3, gtsam::Pose3> {
 public:
  using Base = gtsam::NoiseModelFactor3<gtsam::Pose2, gtsam::Pose3, gtsam::Pose3>;
  TagCornerFactor(gtsam::Key robot_key, gtsam::Key landmark_key, gtsam::Key correction_key,
                  const gtsam::Pose3& base_camera, const std::array<double, 8>& corners,
                  const std::array<double, 9>& camera_matrix,
                  const std::array<double, 5>& distortion, double tag_size,
                  const gtsam::SharedNoiseModel& noise);

  gtsam::Vector evaluateError(const gtsam::Pose2& map_base, const gtsam::Pose3& map_tag,
                              const gtsam::Pose3& camera_correction,
                              gtsam::OptionalMatrixType H_robot,
                              gtsam::OptionalMatrixType H_landmark,
                              gtsam::OptionalMatrixType H_correction) const override;

 private:
  gtsam::Vector8 residual(const gtsam::Pose2&, const gtsam::Pose3&, const gtsam::Pose3&) const;
  gtsam::Pose3 base_camera_;
  std::array<double, 8> corners_{};
  std::array<double, 9> camera_matrix_{};
  std::array<double, 5> distortion_{};
  double tag_size_{};
};

}  // namespace robot_mapping
