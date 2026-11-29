#pragma once

#include <utility>
#include <vector>

#include "maglevcontrol/interfaces.hpp"

namespace maglevcontrol {

// Setpoint steps: each (start_time_s, pose) holds until the next one starts.
class PiecewiseConstantReference final : public Reference {
 public:
  explicit PiecewiseConstantReference(std::vector<std::pair<double, Pose>> schedule);
  Pose pose_mmdeg(double time_s) const override;
  Axes velocity_mmdeg_per_s(double) const override { return {}; }

 private:
  std::vector<double> times_s_;
  std::vector<Pose> poses_;
};

}  // namespace maglevcontrol
