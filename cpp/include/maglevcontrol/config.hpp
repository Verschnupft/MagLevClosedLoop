#pragma once

#include <array>

#include "maglevcontrol/types.hpp"

// Stage parameters. The values live in the Python `ClosedLoopConfig`; these structs only carry them.
namespace maglevcontrol {

enum class MotionModel { kConstantVelocity, kConstantAcceleration };

struct KalmanConfig {
  MotionModel motion_model = MotionModel::kConstantAcceleration;
  // SI per axis (m or rad).
  Axes process_psd{};
  Axes measurement_std{};
  Axes initial_rate_std{};
  Axes initial_acceleration_std{};
};

struct GaussNewtonConfig {
  int max_iterations = 1;
  double step_tolerance = 0.0;  // norm of the pose update in m and rad
  // Approximation (CUDA estimator only): evaluate the field and its spatial gradient once at each sensor package
  // centre and shift it linearly to the three Hall elements, B(e) = B(c) + grad B (e - c).
  bool fast_field = false;
};

struct LowPassConfig {
  double cutoff_hz = 0.0;
};

// Units follow the pose: mm, deg, s.
struct CascadedPidConfig {
  Axes position_kp_per_s{};
  Axes velocity_kp{};
  Axes velocity_ki{};
  Axes velocity_kd{};
  double derivative_filter_n = 0.0;
  Axes wrench_offset{};
};

struct ImcTuningConfig {
  Axes lambda_velocity_s{};
  double position_to_velocity_ratio = 0.0;
  double integral_time_to_lambda_ratio = 0.0;  // infinity: pure IMC (integral time m / c)
};

struct HalbachActuationConfig {
  double halbach_offset_large_mm = 0.0;
  double halbach_offset_small_mm = 0.0;
  Vec2 halbach_dims_mm{};  // width, length
  Vec2 coil_dims_mm{};     // width, length
  double pole_pair_length_mm = 0.0;
  double coil_ref_offset_mm = 0.0;
  Vec2 phi_offset_rad{};  // x-coils, y-coils
  double force_k_xy_N_per_incr = 0.0;
  Vec3 force_k_z_poly{};  // k_z(z_m) = p0 z^2 + p1 z + p2 in N/incr
};

}  // namespace maglevcontrol
