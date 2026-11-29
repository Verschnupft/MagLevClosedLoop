#pragma once

#include <array>
#include <span>
#include <vector>

#include "maglevcontrol/plant.hpp"

namespace maglevcontrol {

// Forward model of the mover field at the Hall sensors, for model-based estimators.
class HallFieldModel : public Checked {
 public:
  static constexpr std::size_t kWindowValues = kSensorsPerTile * 3;

  virtual ~HallFieldModel() = default;
  virtual std::size_t sensor_count() const = 0;
  // Field of the given sensors in counts, order [By, Bx, Bz], for a world pose (m, rad).
  // `jacobian` (row-major 150 x 6, per world pose coordinate) is filled when it is not empty.
  virtual void linearize(const std::array<double, 6>& world_pose, const std::array<std::size_t, kSensorsPerTile>& sensors,
                         std::span<double, kWindowValues> field, std::span<double> jacobian) const = 0;
};

// Exact field of the nominal mover (finite cuboid magnets, MagLevSim `cuboid_field_exact`) with one position offset per
// Hall element. The Jacobian is exact (forward-mode differentiation).
class CuboidHallFieldModel final : public HallFieldModel {
 public:
  explicit CuboidHallFieldModel(const PlantModel& plant);
  std::size_t sensor_count() const override { return elements_m_.size(); }
  void linearize(const std::array<double, 6>& world_pose, const std::array<std::size_t, kSensorsPerTile>& sensors,
                 std::span<double, kWindowValues> field, std::span<double> jacobian) const override;

 private:
  std::vector<std::array<Vec3, 3>> elements_m_;  // per sensor: position of the element that measures world x, y, z
  std::vector<Magnet> magnets_;
  double counts_per_tesla_;
};

}  // namespace maglevcontrol
