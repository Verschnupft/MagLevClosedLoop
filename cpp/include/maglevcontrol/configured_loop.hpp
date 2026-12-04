#pragma once

#include <memory>
#include <span>
#include <string_view>

#include "maglevcontrol/actuation/halbach_dq.hpp"
#include "maglevcontrol/control/cascaded_pid.hpp"
#include "maglevcontrol/control_loop.hpp"
#include "maglevcontrol/estimation/initial_pose.hpp"
#include "maglevcontrol/estimation/neural.hpp"
#include "maglevcontrol/parameters.hpp"
#include "maglevcontrol/reference/scheduled_motion.hpp"

namespace maglevcontrol {

// Start pose for `ConfiguredLoop::init`, before the loop runs (coils off): `InitialPoseEstimator` with the CPU MLP of
// the network file (always written by the adapter; the log MLP for Gauss-Newton) on `initial_pose.frames` frames.
// Host: `init`, then `add` each cycle until `done`, then `pose_mmdeg()` into `ConfiguredLoop::init`.
class ConfiguredInitialPose {
 public:
  Status init(std::string_view parameters, std::span<const unsigned char> network);
  Status add(std::span<const double> hall_counts, bool& done) {
    done = false;
    if (!estimator_) return {StatusCode::kNotInitialized, "ConfiguredInitialPose::init was not called"};
    return estimator_->add(hall_counts, done);
  }
  Pose pose_mmdeg() const { return estimator_ ? estimator_->pose_mmdeg() : Pose{}; }
  std::size_t tile_count() const { return plant_.tile_count(); }

 private:
  ParameterFile file_;
  PlantModel plant_;
  std::unique_ptr<NeuralPoseEstimator> network_;
  std::unique_ptr<InitialPoseEstimator> estimator_;
};

// Composition root for a hardware host: the CPU stages and the `ControlLoop`, built from a parameter file
// (`estimator = gauss_newton` or `neural`, `motion_filter = kalman` or `low_pass`) and, for the neural estimator, a
// network file. The coil-field compensation comes from the host and must outlive this object. All allocation happens
// in `init`. The host gives the start pose (e.g. from `ConfiguredInitialPose`). `reference()` is the motion sequence
// of the file (`motion.*`, targets relative to the start pose, e.g. lift and landing); the host passes
// `reference().pose_mmdeg(t)` to `step`, t from the last `reset`, and decides what follows `reference().done(t)`.
class ConfiguredLoop {
 public:
  Status init(std::string_view parameters, std::span<const unsigned char> network, CoilFieldCompensation& compensation,
              const Pose& initial_pose_mmdeg);
  // To the start pose of `init`.
  Status reset() { return loop_.reset(initial_pose_mmdeg_); }
  Status step(std::span<const double> hall_counts, std::span<const double> coil_currents_abc,
              const Pose& reference_mmdeg, std::span<double> command, CycleResult& result) {
    return loop_.step(hall_counts, coil_currents_abc, reference_mmdeg, command, result);
  }
  const PlantModel& plant() const { return plant_; }
  const Pose& initial_pose_mmdeg() const { return initial_pose_mmdeg_; }
  const ScheduledMotionProfile& reference() const { return *reference_; }

 private:
  Status build_estimator(std::span<const unsigned char> network);
  Status build_motion_filter();
  Status build_reference();

  ParameterFile file_;
  PlantModel plant_;
  Pose initial_pose_mmdeg_{};
  std::unique_ptr<PoseEstimator> estimator_;
  std::unique_ptr<MotionFilter> motion_filter_;
  std::unique_ptr<CascadedPidController> controller_;
  std::unique_ptr<HalbachDqActuation> actuation_;
  std::unique_ptr<ScheduledMotionProfile> reference_;
  ControlLoop loop_;
};

}  // namespace maglevcontrol
