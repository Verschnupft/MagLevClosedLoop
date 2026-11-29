#pragma once

#include <optional>
#include <span>

#include "maglevcontrol/types.hpp"

// Stage interfaces of the closed loop. A stage knows only these types, never another concrete stage.
// Hall data are flat (tile_count, 50, 3) arrays in counts, axis order [By, Bx, Bz].
// Coil currents and commands are flat (tile_count, 24, 3) arrays; a command is [d_incr, q_incr, electrical_angle_rad].
namespace maglevcontrol {

class Reference {
 public:
  virtual ~Reference() = default;
  virtual Pose pose_mmdeg(double time_s) const = 0;
  virtual Axes velocity_mmdeg_per_s(double time_s) const = 0;
};

class CoilFieldCompensation {
 public:
  virtual ~CoilFieldCompensation() = default;
  // Writes the Hall data without the stator coil field to `compensated` (same size as `hall_counts`).
  virtual void compensate(std::span<const double> hall_counts, std::span<const double> coil_currents_abc,
                          std::span<double> compensated) = 0;
};

class PoseEstimator {
 public:
  virtual ~PoseEstimator() = default;
  // `prior_mmdeg`: the last output pose of the loop; it selects the sensor window.
  // `initial_mmdeg`: the motion-filter prediction; start value and symmetry branch.
  virtual Pose estimate(std::span<const double> hall_counts, const Pose& prior_mmdeg, const Pose& initial_mmdeg) = 0;
};

struct MotionEstimate {
  Pose pose;
  Axes velocity;  // mm/s and deg/s
};

class MotionFilter {
 public:
  virtual ~MotionFilter() = default;
  virtual void reset(const Pose& initial_pose_mmdeg) = 0;
  // Predicted pose for the current cycle, before the estimate. `input`: the wrench that acted on the mover since the
  // last cycle (empty when unknown). Filters without an input model ignore it.
  virtual Pose predict(const std::optional<Wrench>& input) = 0;
  virtual MotionEstimate update(const Pose& pose_mmdeg) = 0;
};

class Controller {
 public:
  virtual ~Controller() = default;
  virtual void reset() = 0;
  // `reference_velocity`: time derivative of the reference (mm/s, deg/s), for feed-forward.
  // `achieved_wrench`: what the actuation realized of the previous wrench (empty in the first cycle), for anti-windup.
  virtual Wrench compute(const Pose& pose_mmdeg, const Axes& velocity, const Pose& reference_mmdeg,
                         const Axes& reference_velocity, const std::optional<Wrench>& achieved_wrench) = 0;
};

class Actuation {
 public:
  virtual ~Actuation() = default;
  // Writes the coil command to `command` and returns the wrench the (limited) command achieves.
  virtual Wrench compute(const Wrench& wrench, const Pose& pose_mmdeg, std::span<double> command) = 0;
};

}  // namespace maglevcontrol
