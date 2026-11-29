#pragma once

#include <memory>

#include "maglevcontrol/config.hpp"
#include "maglevcontrol/estimation/hall_field_model.hpp"
#include "maglevcontrol/interfaces.hpp"
#include "maglevcontrol/plant.hpp"

namespace maglevcontrol {

// Gauss-Newton inverse of a mover-field model on the 50-sensor window under the mover.
// As `cpp_parallel_taylor_1_element_offsets` in MagLevPoseEstimation (with `CuboidHallFieldModel`): the window around the
// prior pose and (default) one first-order step from the initial pose. The least-squares step uses a Householder QR.
class GaussNewtonPoseEstimator final : public PoseEstimator {
 public:
  static constexpr std::size_t kWindowValues = HallFieldModel::kWindowValues;

  GaussNewtonPoseEstimator(const PlantModel& plant, const GaussNewtonConfig& config,
                           std::unique_ptr<HallFieldModel> field_model);
  Status estimate(std::span<const double> hall_counts, const Pose& prior_mmdeg, const Pose& initial_mmdeg,
                  Pose& pose_mmdeg) override;

 private:
  GaussNewtonConfig config_;
  SensorWindow window_;
  std::unique_ptr<HallFieldModel> field_model_;
  std::size_t hall_values_;
  Vec2 half_array_mm_;
};

}  // namespace maglevcontrol
