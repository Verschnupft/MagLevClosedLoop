#include "maglevcontrol/filtering/low_pass_difference.hpp"

#include <cmath>

#include "maglevcontrol/rotation.hpp"

namespace maglevcontrol {

LowPassDifferenceFilter::LowPassDifferenceFilter(const LowPassConfig& config, double dt_s) : dt_s_(dt_s) {
  require(dt_s > 0.0, "dt_s must be positive");
  for (std::size_t axis = 0; axis < 6; ++axis) {
    require(std::isfinite(config.cutoff_rad_s[axis]) && config.cutoff_rad_s[axis] > 0.0,
            "low-pass cutoff must be positive and finite");
    alpha_[axis] = 1.0 - std::exp(-config.cutoff_rad_s[axis] * dt_s);  // pole of the continuous low-pass
  }
}

void LowPassDifferenceFilter::reset(const Pose& initial_pose_mmdeg) {
  pose_ = initial_pose_mmdeg;
  velocity_ = {};
  cycles_since_estimate_ = 0;
  started_ = false;
}

MotionEstimate LowPassDifferenceFilter::update(const std::optional<Pose>& pose_mmdeg) {
  ++cycles_since_estimate_;
  if (pose_mmdeg) {
    // On the same yaw branch the estimate stays bit-identical (align_yaw_branch recomputes roll and pitch).
    const bool same_branch = std::nearbyint((pose_[5] - (*pose_mmdeg)[5]) / 90.0) == 0.0;
    const Pose aligned = same_branch ? *pose_mmdeg : align_yaw_branch(*pose_mmdeg, pose_[5]);
    // The first estimate after a reset only sets the pose: the reset pose is a guess, not a measurement.
    if (started_) {
      const double elapsed_s = cycles_since_estimate_ * dt_s_;
      for (std::size_t axis = 0; axis < 6; ++axis) {
        double difference = aligned[axis] - pose_[axis];
        if (axis == 3 || axis == 4) difference = wrap_deg(difference);
        velocity_[axis] += alpha_[axis] * (difference / elapsed_s - velocity_[axis]);
      }
    }
    pose_ = aligned;
    cycles_since_estimate_ = 0;
    started_ = true;
  }
  return {pose_, velocity_};
}

}  // namespace maglevcontrol
