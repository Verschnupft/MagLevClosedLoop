#pragma once

#include <array>
#include <cstddef>

#include "maglevcontrol/config.hpp"
#include "maglevcontrol/interfaces.hpp"
#include "maglevcontrol/plant.hpp"

namespace maglevcontrol {

// Linear Kalman filter on the estimated pose with a constant-velocity (CV) or constant-acceleration (CA) model.
// Port of MagLevPoseEstimation `ConstantMotionModel` + `PoseMeasurement` (`filtering/ekf.py`): continuous white-noise
// process covariance, constant R, Joseph-form update, the first measurement sets the pose with covariance R.
// Each measurement moves to the 90-degree yaw branch nearest the prediction; roll and pitch innovations wrap.
// F, Q, P0 and R are block diagonal, so this runs one independent filter per axis. Internally SI (m, rad).
// With a `plant`, `predict` adds the known control input: x += G u, G = [t^2/2, t, 0], u = acceleration from the wrench
// (F / m + g; torque moved from the pose reference point to the centre of mass, divided by the inertia; small angles).
// The acceleration state then models only the unknown part (damping, actuation model error), driven by Q.
class LinearKalmanFilter final : public MotionFilter {
 public:
  LinearKalmanFilter(const KalmanConfig& config, double dt_s, const PlantModel* plant = nullptr);
  void reset(const Pose& initial_pose_mmdeg) override;
  // In the first cycle the reset pose, as the filter has no measurement yet.
  Pose predict(const std::optional<Wrench>& input) override;
  MotionEstimate update(const Pose& pose_mmdeg) override;

 private:
  static constexpr std::size_t kMaxOrder = 3;
  using Vector = std::array<double, kMaxOrder>;
  using Matrix = std::array<Vector, kMaxOrder>;

  std::size_t order_;
  Matrix f_{};
  Vector g_{};  // input matrix of one axis
  std::array<Matrix, 6> q_{};
  Axes r_{};
  std::array<Vector, 6> initial_variance_{};  // diagonal of P0 per axis
  std::array<Vector, 6> x_{};
  std::array<Matrix, 6> p_{};
  bool started_ = false;
  bool use_input_ = false;
  double inverse_mass_ = 0.0;
  Vec3 gravity_m_s2_{};
  Vec3 com_offset_m_{};
  Vec3 inverse_inertia_{};
};

}  // namespace maglevcontrol
