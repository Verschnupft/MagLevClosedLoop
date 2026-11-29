#include "maglevcontrol/filtering/kalman.hpp"

#include <numbers>

#include "maglevcontrol/rotation.hpp"

namespace maglevcontrol {
namespace {

constexpr double kMmDegToSi[6] = {1e-3, 1e-3, 1e-3, std::numbers::pi / 180.0, std::numbers::pi / 180.0,
                                  std::numbers::pi / 180.0};

}  // namespace

LinearKalmanFilter::LinearKalmanFilter(const KalmanConfig& config, double dt_s, const PlantModel* plant) {
  if (plant != nullptr) {
    use_input_ = true;
    inverse_mass_ = 1.0 / plant->mover_mass_kg;
    gravity_m_s2_ = plant->gravity_m_s2;
    com_offset_m_ = plant->com_offset_local_m;
    for (std::size_t i = 0; i < 3; ++i) inverse_inertia_[i] = 1.0 / plant->inertia_kg_m2[i];
  }
  const double t = dt_s;
  g_ = {t * t / 2, t, 0.0};
  Matrix q{};
  if (config.motion_model == MotionModel::kConstantVelocity) {
    order_ = 2;
    f_ = {{{1, t, 0}, {0, 1, 0}, {0, 0, 0}}};
    q = {{{t * t * t / 3, t * t / 2, 0}, {t * t / 2, t, 0}, {0, 0, 0}}};
  } else {
    order_ = 3;
    f_ = {{{1, t, t * t / 2}, {0, 1, t}, {0, 0, 1}}};
    const double t2 = t * t, t3 = t2 * t, t4 = t3 * t, t5 = t4 * t;
    q = {{{t5 / 20, t4 / 8, t3 / 6}, {t4 / 8, t3 / 3, t2 / 2}, {t3 / 6, t2 / 2, t}}};
  }
  for (std::size_t axis = 0; axis < 6; ++axis) {
    for (std::size_t i = 0; i < kMaxOrder; ++i)
      for (std::size_t j = 0; j < kMaxOrder; ++j) q_[axis][i][j] = config.process_psd[axis] * q[i][j];
    r_[axis] = config.measurement_std[axis] * config.measurement_std[axis];
    initial_variance_[axis] = {r_[axis], config.initial_rate_std[axis] * config.initial_rate_std[axis],
                               config.initial_acceleration_std[axis] * config.initial_acceleration_std[axis]};
  }
}

void LinearKalmanFilter::reset(const Pose& initial_pose_mmdeg) {
  for (std::size_t axis = 0; axis < 6; ++axis) x_[axis] = {initial_pose_mmdeg[axis] * kMmDegToSi[axis], 0.0, 0.0};
  started_ = false;
}

Pose LinearKalmanFilter::predict(const std::optional<Wrench>& input) {
  Axes u{};  // known acceleration in m/s^2 and rad/s^2
  if (use_input_ && input) {
    const Wrench& w = *input;
    const Vec3& c = com_offset_m_;
    // Torque about the centre of mass: tau - c x F (c in the world frame for small tilt).
    const Vec3 torque = {w[3] - (c[1] * w[2] - c[2] * w[1]), w[4] - (c[2] * w[0] - c[0] * w[2]),
                         w[5] - (c[0] * w[1] - c[1] * w[0])};
    for (std::size_t i = 0; i < 3; ++i) {
      u[i] = w[i] * inverse_mass_ + gravity_m_s2_[i];
      u[3 + i] = torque[i] * inverse_inertia_[i];
    }
  }
  if (started_) {
    for (std::size_t axis = 0; axis < 6; ++axis) {
      Vector x{};
      Matrix fp{}, p{};
      for (std::size_t i = 0; i < order_; ++i)
        for (std::size_t k = 0; k < order_; ++k) {
          x[i] += f_[i][k] * x_[axis][k];
          for (std::size_t j = 0; j < order_; ++j) fp[i][j] += f_[i][k] * p_[axis][k][j];
        }
      for (std::size_t i = 0; i < order_; ++i)
        for (std::size_t j = 0; j < order_; ++j) {
          p[i][j] = q_[axis][i][j];
          for (std::size_t k = 0; k < order_; ++k) p[i][j] += fp[i][k] * f_[j][k];
        }
      for (std::size_t i = 0; i < order_; ++i) x[i] += g_[i] * u[axis];
      x_[axis] = x;
      p_[axis] = p;
    }
  }
  Pose pose{};
  for (std::size_t axis = 0; axis < 6; ++axis) pose[axis] = x_[axis][0] / kMmDegToSi[axis];
  return pose;
}

MotionEstimate LinearKalmanFilter::update(const Pose& pose_mmdeg) {
  const Pose aligned = align_yaw_branch(pose_mmdeg, x_[5][0] / kMmDegToSi[5]);
  for (std::size_t axis = 0; axis < 6; ++axis) {
    const double z = aligned[axis] * kMmDegToSi[axis];
    auto& x = x_[axis];
    auto& p = p_[axis];
    if (!started_) {
      x[0] = z;
      p = {};
      for (std::size_t i = 0; i < order_; ++i) p[i][i] = initial_variance_[axis][i];
      continue;
    }
    double innovation = z - x[0];
    if (axis == 3 || axis == 4) innovation = floor_remainder(innovation + std::numbers::pi, 2 * std::numbers::pi) - std::numbers::pi;
    Vector gain{};
    for (std::size_t i = 0; i < order_; ++i) gain[i] = p[i][0] / (p[0][0] + r_[axis]);
    for (std::size_t i = 0; i < order_; ++i) x[i] += gain[i] * innovation;
    // Joseph form with A = I - K H, H = [1, 0, ...].
    Matrix a{}, ap{}, updated{};
    for (std::size_t i = 0; i < order_; ++i)
      for (std::size_t j = 0; j < order_; ++j) a[i][j] = (i == j ? 1.0 : 0.0) - (j == 0 ? gain[i] : 0.0);
    for (std::size_t i = 0; i < order_; ++i)
      for (std::size_t j = 0; j < order_; ++j)
        for (std::size_t k = 0; k < order_; ++k) ap[i][j] += a[i][k] * p[k][j];
    for (std::size_t i = 0; i < order_; ++i)
      for (std::size_t j = 0; j < order_; ++j) {
        updated[i][j] = r_[axis] * gain[i] * gain[j];
        for (std::size_t k = 0; k < order_; ++k) updated[i][j] += ap[i][k] * a[j][k];
      }
    p = updated;
  }
  started_ = true;
  MotionEstimate result{};
  for (std::size_t axis = 0; axis < 6; ++axis) {
    result.pose[axis] = x_[axis][0] / kMmDegToSi[axis];
    result.velocity[axis] = x_[axis][1] / kMmDegToSi[axis];
  }
  return result;
}

}  // namespace maglevcontrol
