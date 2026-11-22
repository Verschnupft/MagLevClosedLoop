#include "maglevcontrol/filtering/difference.hpp"

#include <numbers>

namespace maglevcontrol {

MotionEstimate FiniteDifferenceFilter::update(const Pose& pose_mmdeg) {
  MotionEstimate result{pose_mmdeg, {}};
  for (std::size_t i = 0; i < 6; ++i) result.velocity[i] = (pose_mmdeg[i] - previous_[i]) / dt_s_;
  previous_ = pose_mmdeg;
  return result;
}

LowPassDifferenceFilter::LowPassDifferenceFilter(const LowPassConfig& config, double dt_s) : difference_(dt_s) {
  const double time_constant_s = 1.0 / (2.0 * std::numbers::pi * config.cutoff_hz);
  alpha_ = dt_s / (time_constant_s + dt_s);
}

void LowPassDifferenceFilter::reset(const Pose& initial_pose_mmdeg) {
  difference_.reset(initial_pose_mmdeg);
  velocity_ = {};
}

MotionEstimate LowPassDifferenceFilter::update(const Pose& pose_mmdeg) {
  MotionEstimate result = difference_.update(pose_mmdeg);
  for (std::size_t i = 0; i < 6; ++i) velocity_[i] += alpha_ * (result.velocity[i] - velocity_[i]);
  result.velocity = velocity_;
  return result;
}

}  // namespace maglevcontrol
