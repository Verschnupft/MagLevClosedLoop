#include "maglevcontrol/actuation/halbach_dq.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "maglevcontrol/rotation.hpp"

namespace maglevcontrol {
namespace {

using Matrix6 = std::array<std::array<double, 6>, 6>;

// Inverse of a well-conditioned 6 x 6 matrix by Gauss-Jordan elimination with partial pivoting; false when singular.
bool invert(Matrix6 a, Matrix6& inverse) {
  inverse = {};
  for (std::size_t i = 0; i < 6; ++i) inverse[i][i] = 1.0;
  for (std::size_t column = 0; column < 6; ++column) {
    std::size_t pivot = column;
    for (std::size_t row = column + 1; row < 6; ++row)
      if (std::abs(a[row][column]) > std::abs(a[pivot][column])) pivot = row;
    if (a[pivot][column] == 0.0) return false;
    std::swap(a[column], a[pivot]);
    std::swap(inverse[column], inverse[pivot]);
    const double scale = 1.0 / a[column][column];
    for (std::size_t j = 0; j < 6; ++j) {
      a[column][j] *= scale;
      inverse[column][j] *= scale;
    }
    for (std::size_t row = 0; row < 6; ++row) {
      if (row == column) continue;
      const double factor = a[row][column];
      for (std::size_t j = 0; j < 6; ++j) {
        a[row][j] -= factor * a[column][j];
        inverse[row][j] -= factor * inverse[column][j];
      }
    }
  }
  return true;
}

}  // namespace

HalbachDqActuation::HalbachDqActuation(const PlantModel& plant, const HalbachActuationConfig& config)
    : config_(config), coil_limit_incr_(plant.coil_limit_incr), coil_is_x_(plant.coil_is_x) {
  if (!require(plant.validate())) return;
  require(config.pole_pair_length_mm > 0.0 && config.force_k_xy_N_per_incr != 0.0,
          "pole pair length and lateral force constant must not be zero");
  const double half_x_mm = plant.array_width_m() * 500.0, half_y_mm = plant.array_height_m() * 500.0;
  for (const auto& center : plant.coil_centers_m)
    coil_centers_mm_.push_back({center[0] * 1000.0 + half_x_mm, center[1] * 1000.0 + half_y_mm});

  const double large = config.halbach_offset_large_mm, small = config.halbach_offset_small_mm;
  array_offsets_mm_ = {{{-small, large}, {-large, -small}, {small, -large}, {large, small}}};
  array_is_x_ = {true, false, true, false};
  constexpr double kToleranceMm = 0.01;
  const double along = (config.coil_dims_mm[1] + config.halbach_dims_mm[1]) / 2.0 - kToleranceMm;
  const double across = (config.coil_dims_mm[0] + config.halbach_dims_mm[0]) / 2.0 - kToleranceMm;
  for (std::size_t a = 0; a < kArrays; ++a) thresholds_mm_[a] = array_is_x_[a] ? Vec2{along, across} : Vec2{across, along};
}

HalbachDqActuation::ForceMap HalbachDqActuation::force_to_wrench(double h_m) const {
  const double a = config_.halbach_offset_large_mm / 1000.0;
  const double b = config_.halbach_offset_small_mm / 1000.0;
  return {{{0, 0, 1, 0, 0, 0, 1, 0},
           {1, 0, 0, 0, 1, 0, 0, 0},
           {0, 1, 0, 1, 0, 1, 0, 1},
           {h_m, a, 0, -b, h_m, -a, 0, b},
           {0, b, -h_m, a, 0, -b, -h_m, -a},
           {-b, 0, b, 0, b, 0, -b, 0}}};
}

Status HalbachDqActuation::compute(const Wrench& wrench, const Pose& pose, std::span<double> command, Wrench& achieved) {
  if (!status_.ok()) return status_;
  if (command.size() != coil_centers_mm_.size() * 3) return {StatusCode::kInvalidArgument, "command size does not match the grid"};
  const double z_m = pose[2] / 1000.0;
  const ForceMap map = force_to_wrench(z_m);

  // Minimum-norm array forces: pinv(A) w = A^T (A A^T)^-1 w (A has full row rank).
  Matrix6 gram{};
  for (std::size_t i = 0; i < 6; ++i)
    for (std::size_t j = 0; j < 6; ++j)
      for (std::size_t k = 0; k < 8; ++k) gram[i][j] += map[i][k] * map[j][k];
  Matrix6 gram_inverse{};
  if (!invert(gram, gram_inverse)) return {StatusCode::kNumericalFailure, "force map is singular"};
  std::array<double, 6> dual{};
  for (std::size_t i = 0; i < 6; ++i)
    for (std::size_t j = 0; j < 6; ++j) dual[i] += gram_inverse[i][j] * wrench[j];
  std::array<double, 8> forces{};
  for (std::size_t k = 0; k < 8; ++k)
    for (std::size_t i = 0; i < 6; ++i) forces[k] += map[i][k] * dual[i];

  // All coils under one array carry the same d and q, so the coil limit applies per array.
  const auto& p = config_.force_k_z_poly;
  const double k_z = p[0] * z_m * z_m + p[1] * z_m + p[2];
  if (k_z == 0.0) return {StatusCode::kNumericalFailure, "lift force constant is zero at this height"};
  const double k_xy = config_.force_k_xy_N_per_incr;
  std::array<double, kArrays> d_array{}, q_array{};
  for (std::size_t a = 0; a < kArrays; ++a) {
    d_array[a] = std::clamp(forces[2 * a + 1] / k_z, -coil_limit_incr_, coil_limit_incr_);
    const double q_room = std::sqrt(std::max(coil_limit_incr_ * coil_limit_incr_ - d_array[a] * d_array[a], 0.0));
    q_array[a] = std::max(std::min(forces[2 * a] / k_xy, q_room), -q_room);
  }

  std::array<bool, kArrays> has_coil{};
  for (std::size_t c = 0; c < coil_centers_mm_.size(); ++c) {
    double d = 0.0, q = 0.0, phi = 0.0;
    for (std::size_t a = 0; a < kArrays; ++a) {
      const double dx = pose[0] + array_offsets_mm_[a][0] - coil_centers_mm_[c][0];
      const double dy = pose[1] + array_offsets_mm_[a][1] - coil_centers_mm_[c][1];
      const bool below = std::abs(dx) < thresholds_mm_[a][0] && std::abs(dy) < thresholds_mm_[a][1] &&
                         coil_is_x_[c] == array_is_x_[a];
      if (!below) continue;
      has_coil[a] = true;
      d += d_array[a];
      q += q_array[a];
      // X arrays commutate along y, Y arrays along x.
      const double commutation_mm = array_is_x_[a] ? dy : dx;
      const double offset_rad = config_.phi_offset_rad[array_is_x_[a] ? 0 : 1];
      phi += 2 * std::numbers::pi / config_.pole_pair_length_mm * (commutation_mm - config_.coil_ref_offset_mm) + offset_rad;
    }
    command[3 * c] = d;
    command[3 * c + 1] = q;
    command[3 * c + 2] = floor_remainder(phi, 2 * std::numbers::pi);
  }

  std::array<double, 8> achieved_forces{};
  for (std::size_t a = 0; a < kArrays; ++a) {
    achieved_forces[2 * a] = has_coil[a] ? q_array[a] * k_xy : 0.0;
    achieved_forces[2 * a + 1] = has_coil[a] ? d_array[a] * k_z : 0.0;
  }
  achieved = {};
  for (std::size_t i = 0; i < 6; ++i)
    for (std::size_t k = 0; k < 8; ++k) achieved[i] += map[i][k] * achieved_forces[k];
  return {};
}

}  // namespace maglevcontrol
