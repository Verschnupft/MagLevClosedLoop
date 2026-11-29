#include "maglevcontrol/estimation/gauss_newton.hpp"

#include <cmath>

#include "maglevcontrol/rotation.hpp"

namespace maglevcontrol {
namespace {

// Least-squares solution of the (rows x 6) system by Householder QR; avoids squaring the condition number.
// False for a rank-deficient matrix.
template <std::size_t Rows>
bool solve_least_squares(std::array<std::array<double, 6>, Rows> a, std::array<double, Rows> b, std::array<double, 6>& x) {
  for (std::size_t k = 0; k < 6; ++k) {
    double norm = 0.0;
    for (std::size_t i = k; i < Rows; ++i) norm += a[i][k] * a[i][k];
    norm = std::sqrt(norm);
    if (norm < 1e-300) return false;
    const double alpha = -std::copysign(norm, a[k][k]);
    std::array<double, Rows> v{};
    for (std::size_t i = k; i < Rows; ++i) v[i] = a[i][k];
    v[k] -= alpha;
    double vv = 0.0;
    for (std::size_t i = k; i < Rows; ++i) vv += v[i] * v[i];
    const double tau = 2.0 / vv;
    for (std::size_t j = k + 1; j < 6; ++j) {
      double dot = 0.0;
      for (std::size_t i = k; i < Rows; ++i) dot += v[i] * a[i][j];
      dot *= tau;
      for (std::size_t i = k; i < Rows; ++i) a[i][j] -= dot * v[i];
    }
    double dot = 0.0;
    for (std::size_t i = k; i < Rows; ++i) dot += v[i] * b[i];
    dot *= tau;
    for (std::size_t i = k; i < Rows; ++i) b[i] -= dot * v[i];
    a[k][k] = alpha;
  }
  x = {};
  for (std::size_t i = 6; i-- > 0;) {
    double value = b[i];
    for (std::size_t j = i + 1; j < 6; ++j) value -= a[i][j] * x[j];
    x[i] = value / a[i][i];
  }
  return true;
}

}  // namespace

GaussNewtonPoseEstimator::GaussNewtonPoseEstimator(const PlantModel& plant, const GaussNewtonConfig& config,
                                                   std::unique_ptr<HallFieldModel> field_model)
    : config_(config),
      window_(plant),
      field_model_(std::move(field_model)),
      hall_values_(plant.sensor_positions_m.size() * 3),
      half_array_mm_{plant.array_width_m() * 500.0, plant.array_height_m() * 500.0} {
  require(window_.status());
  require(config.max_iterations >= 1, "max_iterations must be at least 1");
  require(!config.fast_field, "fast_field is implemented only by the CUDA estimator");
  if (require(field_model_ != nullptr, "field model is required")) require(field_model_->status());
  require(field_model_ && field_model_->sensor_count() == plant.sensor_positions_m.size(),
          "field model does not match the plant");
}

Status GaussNewtonPoseEstimator::estimate(std::span<const double> hall_counts, const Pose& prior_mmdeg,
                                          const Pose& initial_mmdeg, Pose& pose_mmdeg) {
  if (!status_.ok()) return status_;
  if (hall_counts.size() != hall_values_) return {StatusCode::kInvalidArgument, "Hall data size does not match the grid"};
  const SensorWindow::Selection window = window_.select(prior_mmdeg[0], prior_mmdeg[1]);
  std::array<double, kWindowValues> measured{};
  for (std::size_t s = 0; s < kSensorsPerTile; ++s)
    for (std::size_t k = 0; k < 3; ++k) measured[3 * s + k] = hall_counts[3 * window.indices[s] + k];

  std::array<double, 6> pose = {(initial_mmdeg[0] - half_array_mm_[0]) / 1000.0,
                                (initial_mmdeg[1] - half_array_mm_[1]) / 1000.0,
                                initial_mmdeg[2] / 1000.0,
                                deg_to_rad(initial_mmdeg[3]),
                                deg_to_rad(initial_mmdeg[4]),
                                deg_to_rad(initial_mmdeg[5])};
  std::array<double, kWindowValues> field{};
  std::array<std::array<double, 6>, kWindowValues> jacobian{};
  for (int iteration = 0; iteration < config_.max_iterations; ++iteration) {
    field_model_->linearize(pose, window.indices, field, std::span<double>(jacobian.front().data(), kWindowValues * 6));
    std::array<double, kWindowValues> residual{};
    for (std::size_t i = 0; i < kWindowValues; ++i) residual[i] = measured[i] - field[i];
    std::array<double, 6> step{};
    if (!solve_least_squares(jacobian, residual, step)) return {StatusCode::kNumericalFailure, "rank-deficient Jacobian"};
    double norm = 0.0;
    for (std::size_t i = 0; i < 6; ++i) {
      pose[i] += step[i];
      norm += step[i] * step[i];
    }
    if (std::sqrt(norm) < config_.step_tolerance) break;
  }
  pose_mmdeg = {pose[0] * 1000.0 + half_array_mm_[0], pose[1] * 1000.0 + half_array_mm_[1], pose[2] * 1000.0,
                rad_to_deg(pose[3]),       rad_to_deg(pose[4]),       rad_to_deg(pose[5])};
  return {};
}

}  // namespace maglevcontrol
