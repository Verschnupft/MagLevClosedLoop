#include "maglevcontrol/reference/trapezoidal_motion.hpp"

#include <algorithm>
#include <cmath>

namespace maglevcontrol {

TrapezoidalMotionProfile::TrapezoidalMotionProfile(const MotionLimits& limits, const Pose& initial_pose_mmdeg)
    : limits_(limits) {
  for (std::size_t i = 0; i < 6; ++i) {
    require(limits.max_velocity[i] > 0.0 && limits.acceleration[i] > 0.0 && limits.deceleration[i] > 0.0,
            "motion limits must be positive");
    moves_[i].position = moves_[i].target = initial_pose_mmdeg[i];
  }
}

bool TrapezoidalMotionProfile::evaluate(const AxisMove& move, double time_s, double& position, double& velocity) const {
  position = move.position;
  velocity = move.velocity;
  double remaining = std::max(time_s - move.start_s, 0.0);
  for (const Segment& segment : move.segments) {
    const double dt = std::min(remaining, segment.duration_s);
    position += velocity * dt + 0.5 * segment.acceleration * dt * dt;
    velocity += segment.acceleration * dt;
    remaining -= dt;
    if (remaining <= 0.0 && dt < segment.duration_s) return true;
  }
  position = move.target;  // removes the rounding of the segment sums
  velocity = 0.0;
  return false;
}

void TrapezoidalMotionProfile::move_to(const Pose& target_mmdeg, double time_s) {
  if (!status_.ok()) return;  // the planning divides by the limits
  for (std::size_t i = 0; i < 6; ++i) {
    AxisMove& move = moves_[i];
    double p0 = 0.0, v0 = 0.0;
    evaluate(move, time_s, p0, v0);
    const double v_max = limits_.max_velocity[i], a = limits_.acceleration[i], d = limits_.deceleration[i];
    move = AxisMove{time_s, p0, v0, target_mmdeg[i], {}};

    // Direction to go after a virtual stop with the deceleration.
    const double rest = target_mmdeg[i] - p0 - v0 * std::abs(v0) / (2.0 * d);
    if (std::abs(rest) < 1e-12) {
      move.segments[3] = {std::abs(v0) / d, -std::copysign(d, v0)};
      continue;
    }
    // Plan in the frame of that direction: u is the velocity, distance the way to the target.
    const double direction = std::copysign(1.0, rest);
    double u = direction * v0;
    double distance = direction * (target_mmdeg[i] - p0);
    if (u < 0.0) {  // moving away: brake to rest first
      move.segments[0] = {-u / d, d};
      distance += u * u / (2.0 * d);
      u = 0.0;
    }
    double peak = v_max;
    if (u > v_max) {
      move.segments[1] = {(u - v_max) / d, -d};
      distance -= (u * u - v_max * v_max) / (2.0 * d);
    } else {
      peak = std::clamp(std::sqrt((distance + u * u / (2.0 * a)) / (1.0 / (2.0 * a) + 1.0 / (2.0 * d))), u, v_max);
      move.segments[1] = {(peak - u) / a, a};
      distance -= (peak * peak - u * u) / (2.0 * a);
    }
    move.segments[2] = {std::max(distance - peak * peak / (2.0 * d), 0.0) / peak, 0.0};
    move.segments[3] = {peak / d, -d};
    for (Segment& segment : move.segments) segment.acceleration *= direction;
  }
}

bool TrapezoidalMotionProfile::done(double time_s) const {
  double position = 0.0, velocity = 0.0;
  return std::none_of(moves_.begin(), moves_.end(),
                      [&](const AxisMove& move) { return evaluate(move, time_s, position, velocity); });
}

Pose TrapezoidalMotionProfile::pose_mmdeg(double time_s) const {
  Pose pose{};
  double velocity = 0.0;
  for (std::size_t i = 0; i < 6; ++i) evaluate(moves_[i], time_s, pose[i], velocity);
  return pose;
}

}  // namespace maglevcontrol
