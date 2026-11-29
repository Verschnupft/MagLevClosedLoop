#pragma once

#include <memory>

#include "maglevcontrol/config.hpp"
#include "maglevcontrol/interfaces.hpp"
#include "maglevcontrol/plant.hpp"

namespace maglevcontrol {

// `GaussNewtonPoseEstimator` with the exact cuboid field model, on a CUDA GPU (double precision).
// Two GPU threads per (window row, magnet) evaluate the field and its exact spatial gradient (forward mode in the three
// local coordinates, the `cuboid::field` formula of `CuboidHallFieldModel` split by corner parity into two halves).
// The pose Jacobian follows by the chain rule. One kernel per iteration: the last thread of a row sums its magnets in a fixed order (deterministic), the
// last block solves the least-squares step by Householder QR in one warp. All iterations of one estimate are captured
// once as a CUDA graph; input and result stay in mapped pinned host memory, so the graph has no copy nodes.
// With `config.fast_field` the field is evaluated once per sensor package and shifted linearly to the elements.
class CudaGaussNewtonPoseEstimator final : public PoseEstimator {
 public:
  CudaGaussNewtonPoseEstimator(const PlantModel& plant, const GaussNewtonConfig& config);
  ~CudaGaussNewtonPoseEstimator() override;
  CudaGaussNewtonPoseEstimator(const CudaGaussNewtonPoseEstimator&) = delete;
  CudaGaussNewtonPoseEstimator& operator=(const CudaGaussNewtonPoseEstimator&) = delete;

  Pose estimate(std::span<const double> hall_counts, const Pose& prior_mmdeg, const Pose& initial_mmdeg) override;

 private:
  struct Device;  // CUDA resources; keeps CUDA types out of this header

  SensorWindow window_;
  std::size_t hall_values_;
  Vec2 half_array_mm_;
  std::unique_ptr<Device> device_;
};

}  // namespace maglevcontrol
