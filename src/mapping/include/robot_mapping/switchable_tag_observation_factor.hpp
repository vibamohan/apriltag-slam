#pragma once
// Robust tag factor whose scalar logit learns whether an observation should
// contribute strongly; the sigmoid weight keeps optimization differentiable.
#include <gtsam/nonlinear/NonlinearFactor.h>

#include "robot_mapping/tag_observation_factor.hpp"
namespace robot_mapping {
class SwitchableTagObservationFactor final
    : public gtsam::NoiseModelFactor3<gtsam::Pose2, gtsam::Pose3, double> {
 public:
  using Base = gtsam::NoiseModelFactor3<gtsam::Pose2, gtsam::Pose3, double>;
  SwitchableTagObservationFactor(gtsam::Key, gtsam::Key, gtsam::Key, const gtsam::Pose3&,
                                 const gtsam::Pose3&, const gtsam::SharedNoiseModel&);
  gtsam::Vector evaluateError(const gtsam::Pose2&, const gtsam::Pose3&, const double&,
                              gtsam::OptionalMatrixType = nullptr,
                              gtsam::OptionalMatrixType = nullptr,
                              gtsam::OptionalMatrixType = nullptr) const override;
  const gtsam::Pose3& measurement() const { return measurement_; }
  const gtsam::Pose3& base_camera() const { return base_camera_; }

 private:
  gtsam::Pose3 measurement_, base_camera_;
};
}  // namespace robot_mapping
