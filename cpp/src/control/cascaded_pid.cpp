#include "maglevcontrol/control/cascaded_pid.hpp"

namespace maglevcontrol {

CascadedPidController::CascadedPidController(const CascadedPidConfig& config, double dt_s)
    : config_(config), dt_s_(dt_s) {
  for (std::size_t i = 0; i < 6; ++i) kaw_[i] = config.velocity_kp[i] != 0.0 ? config.velocity_ki[i] / config.velocity_kp[i] : 0.0;
  reset();
}

void CascadedPidController::reset() {
  previous_velocity_ = {};
  previous_error_ = {};
  integral_ = {};
  derivative_ = {};
  previous_wrench_.reset();
}

Wrench CascadedPidController::compute(const Pose& pose, const Axes& velocity, const Pose& reference,
                                      const Axes& reference_velocity, const std::optional<Wrench>& achieved_wrench) {
  const double decay = 1.0 / (1.0 + dt_s_ * config_.derivative_filter_n);
  Wrench wrench{};
  for (std::size_t i = 0; i < 6; ++i) {
    const double velocity_error =
        config_.position_kp_per_s[i] * (reference[i] - pose[i]) + reference_velocity[i] - velocity[i];
    // Back-calculation: the part of the last wrench the actuation could not realize drains the integral.
    const double windup = achieved_wrench && previous_wrench_ ? (*achieved_wrench)[i] - (*previous_wrench_)[i] : 0.0;
    integral_[i] += dt_s_ * (config_.velocity_ki[i] * previous_error_[i] + kaw_[i] * windup);
    previous_error_[i] = velocity_error;
    derivative_[i] = decay * derivative_[i] -
                     decay * config_.velocity_kd[i] * config_.derivative_filter_n * (velocity[i] - previous_velocity_[i]);
    previous_velocity_[i] = velocity[i];
    wrench[i] = config_.wrench_offset[i] + config_.velocity_kp[i] * velocity_error + integral_[i] + derivative_[i];
  }
  previous_wrench_ = wrench;
  return wrench;
}

}  // namespace maglevcontrol
