#pragma once

#include <optional>
#include <span>
#include <vector>

#include "maglevcontrol/config.hpp"
#include "maglevcontrol/interfaces.hpp"

namespace maglevcontrol {

// Why an estimate was not used (first failed check).
enum class Rejection { kNone, kHallData, kCompensation, kEstimator, kNotFinite, kWorkspace, kTilt, kInnovation };

struct CycleResult {
  Pose estimated_pose;
  Pose filtered_pose;
  Axes velocity;
  Wrench wrench;           // requested by the controller
  Wrench achieved_wrench;  // realized by the limited command
  Rejection rejection = Rejection::kNone;
  int rejected_cycles = 0;  // rejected estimates in a row
};

// One control cycle from Hall data to coil command. The plant (simulator or hardware) stays outside.
// Two-phase set-up for hosts that create objects themselves: default-construct, then `init` with the stages.
// The loop does not own the stages; they must outlive it (or the next `init`).
// As `FilteredPoseEstimator` in MagLevPoseEstimation: predict, estimate from the prediction, update.
// The command of cycle k must act in cycle k + 1 (one sample of transport delay, as on the hardware).
// Plausibility: the Hall data and each estimate are checked (`PlausibilityConfig`). A rejected estimate is replaced by
// the filter prediction. After too many rejections in a row, or when a stage fails, `step` returns the error, writes a
// zero command and keeps doing so until `reset` (the host decides what follows, e.g. landing).
class ControlLoop {
 public:
  ControlLoop() = default;

  // Injects the stages and sets the start pose (the first prior of the estimator).
  // `hall_value_count`: Hall values per cycle (tile_count * 150); the buffers are reserved here, not in the cycle.
  Status init(CoilFieldCompensation& compensation, PoseEstimator& estimator, MotionFilter& motion_filter,
              Controller& controller, Actuation& actuation, std::size_t hall_value_count,
              const PlausibilityConfig& plausibility, const Pose& initial_pose_mmdeg);
  bool initialized() const { return estimator_ != nullptr; }
  // Back to the start state with the same stages; clears a stopped loop.
  Status reset(const Pose& initial_pose_mmdeg);
  // Cyclic call: measured Hall data, coil currents and the reference in; the coil command (written to `command`) and
  // the cycle signals (estimated and filtered pose, velocity, wrench, rejection) out.
  Status step(std::span<const double> hall_counts, std::span<const double> coil_currents_abc,
              const Pose& reference_mmdeg, std::span<double> command, CycleResult& result);

 private:
  bool hall_plausible(std::span<const double> hall_counts) const;
  Rejection check_estimate(const Pose& estimate, const Pose& prediction) const;
  Status stop(Status reason, std::span<double> command);

  CoilFieldCompensation* compensation_ = nullptr;
  PoseEstimator* estimator_ = nullptr;
  MotionFilter* motion_filter_ = nullptr;
  Controller* controller_ = nullptr;
  Actuation* actuation_ = nullptr;
  PlausibilityConfig plausibility_{};
  std::vector<double> compensated_;
  Pose pose_{};
  int rejected_cycles_ = 0;
  Status stopped_{};  // not ok: the loop has stopped
  std::optional<Wrench> achieved_wrench_;  // of the last cycle
  // Of the cycle before: the command of cycle k acts from k + 1 to k + 2, and the Hall data of cycle k are sampled
  // before the command of cycle k - 1 acts. So the interval from k - 1 to k carries the command of cycle k - 2.
  std::optional<Wrench> acting_wrench_;
};

}  // namespace maglevcontrol
