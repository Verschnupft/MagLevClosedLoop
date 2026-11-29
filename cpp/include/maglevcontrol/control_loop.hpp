#pragma once

#include <optional>
#include <span>
#include <vector>

#include "maglevcontrol/interfaces.hpp"

namespace maglevcontrol {

struct CycleResult {
  Pose estimated_pose;
  Pose filtered_pose;
  Axes velocity;
  Wrench wrench;           // requested by the controller
  Wrench achieved_wrench;  // realized by the limited command
};

// One control cycle from Hall data to coil command. The plant (simulator or hardware) stays outside.
// Two-phase set-up for hosts that create objects themselves: default-construct, then `init` with the stages.
// The loop does not own the stages; they must outlive it (or the next `init`).
// As `FilteredPoseEstimator` in MagLevPoseEstimation: predict, estimate from the prediction, update.
// The command of cycle k must act in cycle k + 1 (one sample of transport delay, as on the hardware).
class ControlLoop {
 public:
  ControlLoop() = default;

  // Injects the stages and sets the start pose (the first prior of the estimator).
  // `hall_value_count`: Hall values per cycle (tile_count * 150); the buffers are reserved here, not in the cycle.
  void init(CoilFieldCompensation& compensation, PoseEstimator& estimator, MotionFilter& motion_filter,
            Controller& controller, Actuation& actuation, std::size_t hall_value_count, const Pose& initial_pose_mmdeg);
  bool initialized() const { return estimator_ != nullptr; }
  // Back to the start state with the same stages.
  void reset(const Pose& initial_pose_mmdeg);
  // Cyclic call: measured Hall data, coil currents, the reference and its velocity in; the coil command (written to
  // `command`) and the cycle signals (estimated and filtered pose, velocity, wrench) out.
  CycleResult step(std::span<const double> hall_counts, std::span<const double> coil_currents_abc,
                   const Pose& reference_mmdeg, const Axes& reference_velocity, std::span<double> command);

 private:
  CoilFieldCompensation* compensation_ = nullptr;
  PoseEstimator* estimator_ = nullptr;
  MotionFilter* motion_filter_ = nullptr;
  Controller* controller_ = nullptr;
  Actuation* actuation_ = nullptr;
  std::vector<double> compensated_;
  Pose pose_{};
  std::optional<Wrench> achieved_wrench_;  // of the last cycle
  // Of the cycle before: the command of cycle k acts from k + 1 to k + 2, and the Hall data of cycle k are sampled
  // before the command of cycle k - 1 acts. So the interval from k - 1 to k carries the command of cycle k - 2.
  std::optional<Wrench> acting_wrench_;
};

}  // namespace maglevcontrol
