#include "maglevcontrol/control/imc.hpp"

#include <algorithm>
#include <limits>
#include <numbers>

namespace maglevcontrol {

CascadedPidConfig imc_cascade_gains(const ImcTuningConfig& tuning, const PlantModel& plant) {
  const double inertia[6] = {plant.mover_mass_kg,   plant.mover_mass_kg,   plant.mover_mass_kg,
                             plant.inertia_kg_m2[0], plant.inertia_kg_m2[1], plant.inertia_kg_m2[2]};
  const double damping[6] = {plant.linear_damping_N_s_per_m[0],      plant.linear_damping_N_s_per_m[1],
                             plant.linear_damping_N_s_per_m[2],      plant.angular_damping_N_m_s_per_rad[0],
                             plant.angular_damping_N_m_s_per_rad[1], plant.angular_damping_N_m_s_per_rad[2]};
  CascadedPidConfig gains{};
  for (std::size_t i = 0; i < 6; ++i) {
    const double per_si = i < 3 ? 1e-3 : std::numbers::pi / 180.0;  // controller units -> SI
    const double lambda = tuning.lambda_velocity_s[i];
    gains.position_kp_per_s[i] = 1.0 / (lambda * tuning.position_to_velocity_ratio);
    gains.velocity_kp[i] = inertia[i] / lambda * per_si;
    const double plant_time_s = damping[i] > 0.0 ? inertia[i] / damping[i] : std::numeric_limits<double>::infinity();
    const double integral_time_s = std::min(plant_time_s, tuning.integral_time_to_lambda_ratio * lambda);
    gains.velocity_ki[i] = gains.velocity_kp[i] / integral_time_s;
  }
  gains.wrench_offset[2] = -plant.gravity_m_s2[2] * plant.mover_mass_kg;
  return gains;
}

}  // namespace maglevcontrol
