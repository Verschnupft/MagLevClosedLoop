#pragma once

#include <array>

#include "maglevcontrol/types.hpp"

// Stage parameters. The values live in the Python `ClosedLoopConfig`; these structs only carry them.
namespace maglevcontrol {

struct KalmanConfig {
  // SI per axis (m or rad).
  Axes process_psd{};
  Axes measurement_std{};
  Axes initial_rate_std{};
  Axes initial_acceleration_std{};
};

// Cutoff per axis of `LowPassDifferenceFilter`, in rad/s.
struct LowPassConfig {
  Axes cutoff_rad_s{};
};

struct GaussNewtonConfig {
  int max_iterations = 1;
  double step_tolerance = 0.0;  // norm of the pose update in m and rad
  // Approximation (CUDA estimator only): evaluate the field and its spatial gradient once at each sensor package
  // centre and shift it linearly to the three Hall elements, B(e) = B(c) + grad B (e - c).
  bool fast_field = false;
};

// Units follow the pose: mm, deg, s.
struct CascadedPidConfig {
  Axes position_kp_per_s{};
  Axes velocity_kp{};
  Axes velocity_ki{};
  Axes wrench_offset{};
};

// Units follow the pose: mm/s and mm/s^2, deg/s and deg/s^2.
struct MotionLimits {
  Axes max_velocity{};
  Axes acceleration{};
  Axes deceleration{};
};

struct ImcTuningConfig {
  Axes lambda_velocity_s{};
  double position_to_velocity_ratio = 0.0;
  double integral_time_to_lambda_ratio = 0.0;  // infinity: pure IMC (integral time m / c)
};

// Checks of ControlLoop on every estimate; units follow the pose (mm, deg). A failed check rejects the estimate: the
// loop runs on the filter prediction and, after `max_rejected_cycles` rejections in a row, stops with a zero command.
struct PlausibilityConfig {
  double max_hall_counts = 0.0;  // |value| above: saturated or broken Hall data
  Vec2 x_range_mm{};             // [min, max] of the estimated pose
  Vec2 y_range_mm{};
  Vec2 z_range_mm{};
  double max_tilt_deg = 0.0;  // |roll|, |pitch|
  Axes max_innovation{};      // |estimate - filter prediction| per axis
  int max_rejected_cycles = 0;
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
