#pragma once

#include <array>
#include <vector>

#include "maglevcontrol/config.hpp"
#include "maglevcontrol/interfaces.hpp"
#include "maglevcontrol/plant.hpp"

namespace maglevcontrol {

// Wrench -> eight Halbach array forces -> d/q increments and electrical angle per coil.
// Ported from MagLevWhiteBox (`ForceTransform`, `BaseWhiteBoxController`).
// Array order X1, Y2, X3, Y4; force order Fy1, Fz1, Fx2, Fz2, Fy3, Fz3, Fx4, Fz4.
// A coil drives an array when its centre lies under that array. Coils of all tiles are candidates, so the stage
// works for any M x N grid. Mover rotation is ignored for coil selection and angle.
// Coil limit with lift priority: d first, q gets the rest, |(d, q)| <= coil limit, per array.
// The per-tile power derating of MagLevSim is not mirrored; it acts only far above hover power.
class HalbachDqActuation final : public Actuation {
 public:
  HalbachDqActuation(const PlantModel& plant, const HalbachActuationConfig& config);
  Status compute(const Wrench& wrench, const Pose& pose_mmdeg, std::span<double> command, Wrench& achieved) override;

 private:
  static constexpr std::size_t kArrays = 4;
  using ForceMap = std::array<std::array<double, 8>, 6>;  // array forces -> wrench
  ForceMap force_to_wrench(double h_m) const;

  HalbachActuationConfig config_;
  double coil_limit_incr_;
  std::vector<Vec2> coil_centers_mm_;  // global frame, like the pose
  std::vector<bool> coil_is_x_;
  std::array<Vec2, kArrays> array_offsets_mm_;
  std::array<bool, kArrays> array_is_x_;
  std::array<Vec2, kArrays> thresholds_mm_;
};

}  // namespace maglevcontrol
