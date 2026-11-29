#include "maglevcontrol/plant.hpp"

#include <cmath>
#include <limits>
#include <map>
#include <utility>

namespace maglevcontrol {
namespace {

constexpr double kLatticePitchMm = 24.0;
constexpr double kKeyPitchMm = 12.0;  // half the lattice pitch: every sensor lies on this grid
constexpr double kWindowCenterMm = 120.0;
constexpr int kShiftsPerTile = 10;  // 240 mm / 24 mm

using Key = std::pair<long long, long long>;

Key lattice_key(double x_mm, double y_mm) {
  return {std::llround(x_mm / kKeyPitchMm), std::llround(y_mm / kKeyPitchMm)};
}

}  // namespace

Status PlantModel::validate() const {
  const auto invalid = [](const char* message) { return Status{StatusCode::kInvalidArgument, message}; };
  if (grid_rows < 1 || grid_cols < 1) return invalid("grid must have at least one tile");
  const std::size_t tiles = tile_count();
  if (sensor_positions_m.size() != tiles * kSensorsPerTile) return invalid("expected 50 sensors per tile");
  if (coil_centers_m.size() != tiles * kCoilsPerTile || coil_is_x.size() != tiles * kCoilsPerTile)
    return invalid("expected 24 coils per tile");
  if (magnets.empty()) return invalid("mover has no magnets");
  if (!(dt_s > 0.0)) return invalid("dt_s must be positive");
  if (!(tile_size_m > 0.0 && counts_per_tesla > 0.0 && coil_limit_incr > 0.0 && mover_mass_kg > 0.0))
    return invalid("tile size, counts per tesla, coil limit and mass must be positive");
  for (const double inertia : inertia_kg_m2)
    if (!(inertia > 0.0)) return invalid("inertia must be positive");
  return {};
}

Vec2 global_xy_to_world_m(const PlantModel& plant, double x_mm, double y_mm) {
  return {x_mm / 1000.0 - plant.array_width_m() / 2.0, y_mm / 1000.0 - plant.array_height_m() / 2.0};
}

SensorWindow::SensorWindow(const PlantModel& plant)
    : shifts_x_((plant.grid_cols - 1) * kShiftsPerTile), shifts_y_((plant.grid_rows - 1) * kShiftsPerTile) {
  if (!require(plant.validate())) return;
  const double half_x_mm = plant.array_width_m() * 500.0, half_y_mm = plant.array_height_m() * 500.0;
  const double tile_mm = plant.tile_size_m * 1000.0;
  std::map<Key, std::size_t> index_of;
  for (std::size_t i = 0; i < plant.sensor_positions_m.size(); ++i) {
    const auto& p = plant.sensor_positions_m[i];
    index_of[lattice_key(p[0] * 1000.0 + half_x_mm, p[1] * 1000.0 + half_y_mm)] = i;
  }

  // The lower-left tile defines the window layout and order (shift 0, 0).
  std::array<Key, kSensorsPerTile> base{};
  bool found = false;
  for (std::size_t tile = 0; tile < plant.tile_count() && !found; ++tile) {
    found = true;
    for (std::size_t s = 0; s < kSensorsPerTile; ++s) {
      const auto& p = plant.sensor_positions_m[tile * kSensorsPerTile + s];
      const double x_mm = p[0] * 1000.0 + half_x_mm, y_mm = p[1] * 1000.0 + half_y_mm;
      found = found && x_mm > 0.0 && x_mm < tile_mm && y_mm > 0.0 && y_mm < tile_mm;
      base[s] = lattice_key(x_mm, y_mm);
    }
  }
  if (!require(found, "no tile at the lower-left array corner")) return;

  indices_.resize(static_cast<std::size_t>(shifts_x_ + 1) * static_cast<std::size_t>(shifts_y_ + 1));
  for (int b = 0; b <= shifts_y_; ++b) {
    for (int a = 0; a <= shifts_x_; ++a) {
      if ((a + b) % 2 == 1) continue;
      auto& window = indices_[static_cast<std::size_t>(b) * (shifts_x_ + 1) + a];
      for (std::size_t s = 0; s < kSensorsPerTile; ++s) {
        const auto it = index_of.find({base[s].first + 2 * a, base[s].second + 2 * b});
        if (!require(it != index_of.end(), "sensor lattice does not repeat across tiles")) return;
        window[s] = it->second;
      }
    }
  }
}

SensorWindow::Selection SensorWindow::select(double x_mm, double y_mm) const {
  const double upper[2] = {static_cast<double>(shifts_x_), static_cast<double>(shifts_y_)};
  const double target[2] = {(x_mm - kWindowCenterMm) / kLatticePitchMm, (y_mm - kWindowCenterMm) / kLatticePitchMm};
  const double base[2] = {std::floor(std::min(std::max(target[0], 0.0), upper[0])),
                          std::floor(std::min(std::max(target[1], 0.0), upper[1]))};
  constexpr int kCorners[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
  double best_distance = std::numeric_limits<double>::infinity();
  int best[2] = {0, 0};
  // Distance to the unclipped target: at the grid edge, a tie would otherwise allow a window
  // shifted inward, which puts the local position outside the training range.
  for (const auto& corner : kCorners) {
    const int a = static_cast<int>(std::min(base[0] + corner[0], upper[0]));
    const int b = static_cast<int>(std::min(base[1] + corner[1], upper[1]));
    if ((a + b) % 2 == 1) continue;
    const double distance = std::hypot(a - target[0], b - target[1]);
    if (distance < best_distance) {
      best_distance = distance;
      best[0] = a;
      best[1] = b;
    }
  }
  return {{best[0] * kLatticePitchMm, best[1] * kLatticePitchMm},
          indices_[static_cast<std::size_t>(best[1]) * (shifts_x_ + 1) + best[0]]};
}

}  // namespace maglevcontrol
