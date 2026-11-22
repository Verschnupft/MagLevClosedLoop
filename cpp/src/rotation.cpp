#include "maglevcontrol/rotation.hpp"

namespace maglevcontrol {

Mat3 euler_deg_to_rotation_matrix(double roll_deg, double pitch_deg, double yaw_deg) {
  return euler_to_rotation_matrix(deg_to_rad(roll_deg), deg_to_rad(pitch_deg), deg_to_rad(yaw_deg));
}

Mat3 multiply(const Mat3& a, const Mat3& b) {
  Mat3 result{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) result[i][j] += a[i][k] * b[k][j];
  return result;
}

Vec3 zyx_euler_deg(const Mat3& r) {
  return {rad_to_deg(std::atan2(r[2][1], r[2][2])), rad_to_deg(std::atan2(-r[2][0], std::hypot(r[0][0], r[1][0]))),
          rad_to_deg(std::atan2(r[1][0], r[0][0]))};
}

Pose align_yaw_branch(const Pose& pose, double reference_yaw_deg) {
  const double k = std::nearbyint((reference_yaw_deg - pose[5]) / 90.0);  // half to even, as torch.round
  const Vec3 angles = zyx_euler_deg(
      multiply(euler_deg_to_rotation_matrix(pose[3], pose[4], pose[5]), euler_deg_to_rotation_matrix(0.0, 0.0, 90.0 * k)));
  Pose out = pose;
  out[3] = angles[0];
  out[4] = angles[1];
  out[5] = pose[5] + 90.0 * k;
  out[5] += wrap_deg(angles[2] - out[5]);
  return out;
}

}  // namespace maglevcontrol
