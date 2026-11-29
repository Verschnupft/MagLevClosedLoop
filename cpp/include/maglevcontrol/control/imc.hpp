#pragma once

#include "maglevcontrol/config.hpp"
#include "maglevcontrol/plant.hpp"

// Cascade gains by internal model control (IMC), as `ImcPidTuning` (PT1 case) in MagLevWhiteBox.
// Plant per axis from the rigid body: m dv/dt = F - c v (rotation: I dw/dt = T - c_w w), so the velocity plant is
// G(s) = K / (T s + 1) with K = 1/c and T = m/c. IMC with closed velocity loop 1 / (lambda s + 1) gives the PI gains
// kp = m / lambda and ki = c / lambda. The outer P gain 1 / lambda_position gives the closed position loop
// 1 / (lambda_position s + 1). Gains use the controller units: N per mm/s and N m per deg/s.
// The IMC integral time m / c cancels the slow plant pole, so a load (payload, force-constant error) decays with
// m / c (about 0.7 s) and ki depends on the poorly known damping c. As SIMC (Skogestad 2003), the integral time is
// limited: Ti = min(m / c, integral_time_to_lambda_ratio * lambda), ki = kp / Ti.
namespace maglevcontrol {

// PI gains only (kd = 0, so `derivative_filter_n` has no effect); gravity feed-forward on Fz.
CascadedPidConfig imc_cascade_gains(const ImcTuningConfig& tuning, const PlantModel& plant);

}  // namespace maglevcontrol
