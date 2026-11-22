#pragma once

#include <cmath>
#include <numbers>

#include "maglevcontrol/types.hpp"

// Euler angles in the MagLevSim convention R = Rz(yaw) Ry(pitch) Rx(roll).
namespace maglevcontrol {

template <class T>
using Matrix3 = std::array<std::array<T, 3>, 3>;

template <class T>
Matrix3<T> euler_to_rotation_matrix(const T& roll_rad, const T& pitch_rad, const T& yaw_rad) {
  using std::cos;
  using std::sin;
  const T cr = cos(roll_rad), sr = sin(roll_rad);
  const T cp = cos(pitch_rad), sp = sin(pitch_rad);
  const T cy = cos(yaw_rad), sy = sin(yaw_rad);
  return {{{cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr},
           {sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr},
           {-sp, cp * sr, cp * cr}}};
}

inline double deg_to_rad(double deg) { return deg * std::numbers::pi / 180.0; }
inline double rad_to_deg(double rad) { return rad * 180.0 / std::numbers::pi; }
// Remainder with the sign of the divisor, as Python and torch.remainder.
inline double floor_remainder(double value, double divisor) { return value - divisor * std::floor(value / divisor); }
inline double wrap_deg(double angle_deg) { return floor_remainder(angle_deg + 180.0, 360.0) - 180.0; }

Mat3 euler_deg_to_rotation_matrix(double roll_deg, double pitch_deg, double yaw_deg);
Mat3 multiply(const Mat3& a, const Mat3& b);
// Inverse of `euler_to_rotation_matrix`: roll, pitch, yaw in deg.
Vec3 zyx_euler_deg(const Mat3& rotation);
// Move the pose to the 90-degree symmetry branch R Rz(k 90) whose yaw is nearest `reference_yaw_deg`.
// Roll and pitch change with the branch. Port of `align_gamma_branch` (MagLevPoseEstimation `neural/kalman.py`).
Pose align_yaw_branch(const Pose& pose_mmdeg, double reference_yaw_deg);

}  // namespace maglevcontrol
