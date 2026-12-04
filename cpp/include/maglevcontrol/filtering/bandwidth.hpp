#pragma once

#include "maglevcontrol/config.hpp"
#include "maglevcontrol/plant.hpp"

// Motion-filter parameters from the bandwidth of the velocity control loop: Kalman process noise Q and the low-pass
// cutoff. The filter sits inside the control loop, so its phase lag must stay small at the loop bandwidth.
// Rule: filter bandwidth = factor x velocity-loop bandwidth, per axis.
// Velocity-loop bandwidth (P part, rigid body): omega_c = kp / m (translation) or kp / I (rotation).
// The steady-state Kalman filter with white noise of order n (3 for the CA model) and measurement variance r has
// Butterworth poles at omega_f = (q / (r dt))^(1 / (2n)), so q = r dt omega_f^(2n).
namespace maglevcontrol {

inline constexpr double kMaxBandwidthFractionOfNyquist = 0.25;  // keeps omega_f dt small, where the rule holds

// Approximate crossover of the velocity loops in rad/s; ignores I and D parts and the transport delay.
Axes velocity_loop_bandwidth_rad_s(const CascadedPidConfig& controller, const PlantModel& plant);
Axes process_psd_for_bandwidth(const Axes& bandwidth_rad_s, const KalmanConfig& config, double dt_s);
// `config` with Q set from the controller.
KalmanConfig kalman_config_for_controller(const KalmanConfig& config, const Axes& bandwidth_factor,
                                          const CascadedPidConfig& controller, const PlantModel& plant);
// Cutoff = factor x velocity-loop bandwidth, at most kMaxBandwidthFractionOfNyquist of the Nyquist frequency.
LowPassConfig low_pass_config_for_controller(const Axes& bandwidth_factor, const CascadedPidConfig& controller,
                                             const PlantModel& plant);

}  // namespace maglevcontrol
