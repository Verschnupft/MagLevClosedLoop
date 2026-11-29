#pragma once

#include "maglevcontrol/config.hpp"
#include "maglevcontrol/interfaces.hpp"

namespace maglevcontrol {

// Motion filter without pose smoothing: the estimate passes through unchanged, the velocity is the backward difference
// of consecutive estimates through a first-order low-pass per axis. The prediction is the last estimate (no motion
// model), so the estimator starts from the previous estimate. A rejected estimate holds pose and velocity; the next
// difference spans the skipped cycles. Each estimate moves to the 90-degree yaw branch of the last pose.
class LowPassDifferenceFilter final : public MotionFilter {
 public:
  LowPassDifferenceFilter(const LowPassConfig& config, double dt_s);
  void reset(const Pose& initial_pose_mmdeg) override;
  Pose predict(const std::optional<Wrench>&) override { return pose_; }
  MotionEstimate update(const std::optional<Pose>& pose_mmdeg) override;

 private:
  double dt_s_ = 0.0;
  Axes alpha_{};  // low-pass gain per cycle
  Pose pose_{};
  Axes velocity_{};
  int cycles_since_estimate_ = 0;
  bool started_ = false;
};

}  // namespace maglevcontrol
