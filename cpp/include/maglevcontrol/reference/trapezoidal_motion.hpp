#pragma once

#include <array>

#include "maglevcontrol/config.hpp"
#include "maglevcontrol/interfaces.hpp"

namespace maglevcontrol {

// Point-to-point setpoint generator, as PLCopen MC_MoveAbsolute on each axis: trapezoidal velocity profile with
// maximum velocity, acceleration and deceleration. The axes move independently. A new target replaces the running
// move (PLCopen "aborting"); the new profile starts from the current setpoint position and velocity, so the setpoint
// stays continuous in position and velocity.
class TrapezoidalMotionProfile final : public Reference {
 public:
  TrapezoidalMotionProfile(const MotionLimits& limits, const Pose& initial_pose_mmdeg);
  void move_to(const Pose& target_mmdeg, double time_s);
  // The setpoint has reached the target (not the mover).
  bool done(double time_s) const;
  Pose pose_mmdeg(double time_s) const override;

 private:
  struct Segment {
    double duration_s = 0.0;
    double acceleration = 0.0;
  };
  struct AxisMove {
    double start_s = 0.0;
    double position = 0.0;
    double velocity = 0.0;
    double target = 0.0;
    std::array<Segment, 4> segments{};  // brake, accelerate (or slow to the maximum), cruise, decelerate
  };
  // Position and velocity of one axis; false after the end of its move.
  bool evaluate(const AxisMove& move, double time_s, double& position, double& velocity) const;

  MotionLimits limits_;
  std::array<AxisMove, 6> moves_{};
};

}  // namespace maglevcontrol
