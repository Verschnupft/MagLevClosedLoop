#pragma once

#include "maglevcontrol/interfaces.hpp"

namespace maglevcontrol {

// Return the ground-truth pose set from outside (simulator). Reference for testing the other stages only.
class OracleEstimator final : public PoseEstimator {
 public:
  void set_true_pose(const Pose& pose_mmdeg) { true_pose_ = pose_mmdeg; }
  Status estimate(std::span<const double>, const Pose&, const Pose&, Pose& pose_mmdeg) override {
    pose_mmdeg = true_pose_;
    return {};
  }

 private:
  Pose true_pose_{};
};

}  // namespace maglevcontrol
