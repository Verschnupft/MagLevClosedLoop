#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "maglevcontrol/status.hpp"
#include "maglevcontrol/types.hpp"

namespace maglevcontrol {

struct Magnet {
  Vec3 offset_m;  // centre in the mover frame
  Vec3 dimensions_m;
  Vec3 polarization_t;
};

// Nominal plant: geometry, mover magnets and rigid body. World frame: metres, origin at the centre of the tile array.
// Tiles are ordered top-left first, row-major; sensors and coils of a tile are contiguous.
struct PlantModel {
  int grid_rows = 1;
  int grid_cols = 1;
  double tile_size_m = 0.24;
  std::vector<Vec3> sensor_positions_m;          // tile_count * 50
  std::array<Vec3, 3> sensor_element_offsets_m{};  // row c: offset of the Hall element that measures world component c
  std::vector<Vec2> coil_centers_m;              // tile_count * 24
  std::vector<bool> coil_is_x;                   // the coil drives the X1/X3 arrays
  std::vector<Magnet> magnets;
  double counts_per_tesla = 0.0;
  double coil_limit_incr = 0.0;  // |(d, q)| per coil
  double mover_mass_kg = 0.0;
  Vec3 inertia_kg_m2{};
  Vec3 linear_damping_N_s_per_m{};
  Vec3 angular_damping_N_m_s_per_rad{};
  Vec3 gravity_m_s2{};
  Vec3 com_offset_local_m{};  // centre of mass relative to the pose reference point, mover frame
  double dt_s = 0.0;

  std::size_t tile_count() const { return static_cast<std::size_t>(grid_rows) * static_cast<std::size_t>(grid_cols); }
  double array_width_m() const { return grid_cols * tile_size_m; }
  double array_height_m() const { return grid_rows * tile_size_m; }
  // Array sizes against the grid and positive physical constants.
  Status validate() const;
};

// Global array coordinates in mm to world metres.
Vec2 global_xy_to_world_m(const PlantModel& plant, double x_mm, double y_mm);

// The single-tile 50-sensor window whose centre is nearest a position and stays on the grid.
// The sensor lattice repeats under shifts (24 a, 24 b) mm with a + b even, so every such window has the
// single-tile sensor layout. Ported from MagLevPoseEstimation `util/sensor_window.py`. Works for any M x N grid.
class SensorWindow : public Checked {
 public:
  struct Selection {
    Vec2 offset_mm;
    std::array<std::size_t, kSensorsPerTile> indices;  // into the flat sensor array (tile_count * 50)
  };

  explicit SensorWindow(const PlantModel& plant);
  Selection select(double x_mm, double y_mm) const;

 private:
  int shifts_x_;
  int shifts_y_;
  std::vector<std::array<std::size_t, kSensorsPerTile>> indices_;  // per shift (a, b), row-major in b
};

}  // namespace maglevcontrol
