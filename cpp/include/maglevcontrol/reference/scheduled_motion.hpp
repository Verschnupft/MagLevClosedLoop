#pragma once

#include <utility>
#include <vector>

#include "maglevcontrol/reference/trapezoidal_motion.hpp"

namespace maglevcontrol {

// A fixed motion sequence: each (start_time_s, target) starts `move_to` of a `TrapezoidalMotionProfile` at its time,
// as a host program would. Example lift and landing: (0, pose at z 4 mm), (3, pose at z 0 mm). Planned in the
// constructor, so `pose_mmdeg` is a pure function of the time.
class ScheduledMotionProfile final : public Reference {
 public:
  ScheduledMotionProfile(const MotionLimits& limits, const Pose& initial_pose_mmdeg,
                         std::vector<std::pair<double, Pose>> targets);
  // The last move has ended (setpoint at the last target, not the mover).
  bool done(double time_s) const;
  Pose pose_mmdeg(double time_s) const override;

 private:
  const TrapezoidalMotionProfile& active(double time_s) const;

  std::vector<double> start_times_s_;
  std::vector<TrapezoidalMotionProfile> profiles_;  // state after each `move_to`; [0]: before the first
};

}  // namespace maglevcontrol
