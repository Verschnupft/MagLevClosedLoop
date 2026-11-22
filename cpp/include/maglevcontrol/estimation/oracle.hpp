#pragma once

#include "maglevcontrol/interfaces.hpp"

namespace maglevcontrol {

// Return the ground-truth pose set from outside (simulator). Reference for testing the other stages only.
class OracleEstimator final : public PoseEstimator {
 public:
  void set_true_pose(const Pose& pose_mmdeg) { true_pose_ = pose_mmdeg; }
  Pose estimate(std::span<const double>, const Pose&, const Pose&) override { return true_pose_; }

 private:
  Pose true_pose_{};
};

}  // namespace maglevcontrol
