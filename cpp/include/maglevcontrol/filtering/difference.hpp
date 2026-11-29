#pragma once

#include "maglevcontrol/config.hpp"
#include "maglevcontrol/interfaces.hpp"

namespace maglevcontrol {

// Pass the pose through; velocity is the backward difference. Amplifies estimation noise.
class FiniteDifferenceFilter final : public MotionFilter {
 public:
  explicit FiniteDifferenceFilter(double dt_s) : dt_s_(dt_s) {}
  void reset(const Pose& initial_pose_mmdeg) override { previous_ = initial_pose_mmdeg; }
  // No motion model: the last pose.
  Pose predict(const std::optional<Wrench>&) override { return previous_; }
  MotionEstimate update(const Pose& pose_mmdeg) override;

 private:
  double dt_s_;
  Pose previous_{};
};

// Pass the pose through; velocity is the backward difference smoothed by a first-order low-pass.
class LowPassDifferenceFilter final : public MotionFilter {
 public:
  LowPassDifferenceFilter(const LowPassConfig& config, double dt_s);
  void reset(const Pose& initial_pose_mmdeg) override;
  Pose predict(const std::optional<Wrench>& input) override { return difference_.predict(input); }
  MotionEstimate update(const Pose& pose_mmdeg) override;

 private:
  FiniteDifferenceFilter difference_;
  double alpha_;
  Axes velocity_{};
};

}  // namespace maglevcontrol
