#include "robot_mapping/switchable_tag_observation_factor.hpp"

/* Switchable-constraint robust baseline. A scalar logit passes through sigmoid
 * and multiplies the ordinary six-dimensional tag residual. Chain-rule
 * Jacobians let optimization suppress an inconsistent observation smoothly. */

#include <cmath>
namespace robot_mapping {
SwitchableTagObservationFactor::SwitchableTagObservationFactor(gtsam::Key x, gtsam::Key l,
                                                               gtsam::Key s, const gtsam::Pose3& m,
                                                               const gtsam::Pose3& e,
                                                               const gtsam::SharedNoiseModel& n)
    : Base(n, x, l, s), measurement_(m), base_camera_(e) {}
gtsam::Vector SwitchableTagObservationFactor::evaluateError(const gtsam::Pose2& x,
                                                            const gtsam::Pose3& l, const double& s,
                                                            gtsam::OptionalMatrixType H1,
                                                            gtsam::OptionalMatrixType H2,
                                                            gtsam::OptionalMatrixType H3) const {
  TagObservationFactor base(key1(), key2(), measurement_, base_camera_,
                            gtsam::noiseModel::Unit::Create(6));
  gtsam::Matrix J1, J2;
  auto raw = base.evaluateError(x, l, H1 ? &J1 : nullptr, H2 ? &J2 : nullptr);
  // Logistic mapping keeps the switch differentiable and bounded in (0, 1).
  double w = 1. / (1. + std::exp(-s));
  if (H1) *H1 = w * J1;
  if (H2) *H2 = w * J2;
  if (H3) {
    H3->resize(6, 1);
    H3->col(0) = w * (1. - w) * raw;
  }
  return w * raw;
}
}  // namespace robot_mapping
