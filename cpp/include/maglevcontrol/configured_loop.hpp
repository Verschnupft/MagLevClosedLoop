#pragma once

#include <memory>
#include <span>
#include <string_view>

#include "maglevcontrol/actuation/halbach_dq.hpp"
#include "maglevcontrol/control/cascaded_pid.hpp"
#include "maglevcontrol/control_loop.hpp"
#include "maglevcontrol/parameters.hpp"

namespace maglevcontrol {

// Composition root for a hardware host: the CPU stages and the `ControlLoop`, built from a parameter file
// (`estimator = gauss_newton` or `neural`, `motion_filter = kalman` or `low_pass`) and, for the neural estimator, a
// network file. The coil-field compensation comes from the host and must outlive this object. All allocation happens
// in `init`.
class ConfiguredLoop {
 public:
  Status init(std::string_view parameters, std::span<const unsigned char> network, CoilFieldCompensation& compensation);
  // To the start pose of the parameter file (`initial_pose_mmdeg`).
  Status reset() { return loop_.reset(initial_pose_mmdeg_); }
  Status step(std::span<const double> hall_counts, std::span<const double> coil_currents_abc,
              const Pose& reference_mmdeg, std::span<double> command, CycleResult& result) {
    return loop_.step(hall_counts, coil_currents_abc, reference_mmdeg, command, result);
  }
  const PlantModel& plant() const { return plant_; }
  const Pose& initial_pose_mmdeg() const { return initial_pose_mmdeg_; }

 private:
  Status build_estimator(std::span<const unsigned char> network);
  Status build_motion_filter();

  ParameterFile file_;
  PlantModel plant_;
  Pose initial_pose_mmdeg_{};
  std::unique_ptr<PoseEstimator> estimator_;
  std::unique_ptr<MotionFilter> motion_filter_;
  std::unique_ptr<CascadedPidController> controller_;
  std::unique_ptr<HalbachDqActuation> actuation_;
  ControlLoop loop_;
};

}  // namespace maglevcontrol
