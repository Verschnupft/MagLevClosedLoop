#include "maglevcontrol/filtering/bandwidth.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace maglevcontrol {

Axes velocity_loop_bandwidth_rad_s(const CascadedPidConfig& controller, const PlantModel& plant) {
  const double inertia[6] = {plant.mover_mass_kg,   plant.mover_mass_kg,   plant.mover_mass_kg,
                             plant.inertia_kg_m2[0], plant.inertia_kg_m2[1], plant.inertia_kg_m2[2]};
  Axes bandwidth{};
  for (std::size_t i = 0; i < 6; ++i) {
    const double per_si_unit = i < 3 ? 1000.0 : 180.0 / std::numbers::pi;  // kp per mm/s or deg/s -> per SI unit
    bandwidth[i] = controller.velocity_kp[i] * per_si_unit / inertia[i];
  }
  return bandwidth;
}

Axes process_psd_for_bandwidth(const Axes& bandwidth_rad_s, const KalmanConfig& config, double dt_s) {
  constexpr int order = 3;  // constant-acceleration model
  const double max_bandwidth = kMaxBandwidthFractionOfNyquist * std::numbers::pi / dt_s;
  Axes psd{};
  for (std::size_t i = 0; i < 6; ++i) {
    const double r = config.measurement_std[i] * config.measurement_std[i];
    psd[i] = r * dt_s * std::pow(std::min(bandwidth_rad_s[i], max_bandwidth), 2 * order);
  }
  return psd;
}

KalmanConfig kalman_config_for_controller(const KalmanConfig& config, const Axes& bandwidth_factor,
                                          const CascadedPidConfig& controller, const PlantModel& plant) {
  Axes bandwidth = velocity_loop_bandwidth_rad_s(controller, plant);
  for (std::size_t i = 0; i < 6; ++i) bandwidth[i] *= bandwidth_factor[i];
  KalmanConfig result = config;
  result.process_psd = process_psd_for_bandwidth(bandwidth, config, plant.dt_s);
  return result;
}

LowPassConfig low_pass_config_for_controller(const Axes& bandwidth_factor, const CascadedPidConfig& controller,
                                             const PlantModel& plant) {
  const Axes bandwidth = velocity_loop_bandwidth_rad_s(controller, plant);
  const double max_bandwidth = kMaxBandwidthFractionOfNyquist * std::numbers::pi / plant.dt_s;
  LowPassConfig config{};
  for (std::size_t i = 0; i < 6; ++i) config.cutoff_rad_s[i] = std::min(bandwidth_factor[i] * bandwidth[i], max_bandwidth);
  return config;
}

}  // namespace maglevcontrol
