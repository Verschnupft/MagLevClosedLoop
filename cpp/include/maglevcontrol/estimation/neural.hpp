#pragma once

#include <memory>
#include <span>
#include <vector>

#include "maglevcontrol/interfaces.hpp"
#include "maglevcontrol/plant.hpp"

// Neural pose estimation with networks trained in MagLevPoseEstimation. Three exchangeable parts:
// the network (standardized Hall window -> standardized outputs), the normalization statistics, and the decoder.
namespace maglevcontrol {

enum class Activation { kIdentity, kRelu, kGelu, kSilu, kElu, kTanh, kLeakyRelu };

struct DenseLayer {
  std::size_t in_dim = 0;
  std::size_t out_dim = 0;
  std::vector<float> weights;  // row-major (out_dim, in_dim), as torch.nn.Linear
  std::vector<float> bias;
  Activation activation = Activation::kIdentity;
};

// Network from the standardized Hall window to standardized outputs.
class PoseNetwork : public Checked {
 public:
  virtual ~PoseNetwork() = default;
  virtual std::size_t input_dim() const = 0;
  virtual std::size_t output_dim() const = 0;
  // `output`: a view of an internal buffer; it stays valid until the next call.
  virtual Status forward(std::span<const float> input, std::span<const float>& output) = 0;
};

// Multilayer perceptron in float32, as the trained network.
class MlpNetwork final : public PoseNetwork {
 public:
  explicit MlpNetwork(std::vector<DenseLayer> layers);
  std::size_t input_dim() const override { return layers_.empty() ? 0 : layers_.front().in_dim; }
  std::size_t output_dim() const override { return layers_.empty() ? 0 : layers_.back().out_dim; }
  Status forward(std::span<const float> input, std::span<const float>& output) override;

 private:
  std::vector<DenseLayer> layers_;
  std::vector<float> buffer_a_;
  std::vector<float> buffer_b_;
};

struct Normalization {
  std::vector<float> input_mean, input_std;    // per Hall value (150)
  std::vector<float> output_mean, output_std;  // per network output
};

class PoseDecoder {
 public:
  virtual ~PoseDecoder() = default;
  virtual std::size_t encoded_dim() const = 0;
  // Pose in the window frame from one de-standardized output; `previous_pose_mmdeg` selects the yaw branch.
  virtual Pose decode(std::span<const double> encoded, const Pose& previous_pose_mmdeg) const = 0;
};

// Plain [x, y, z, roll, pitch, yaw] without symmetry handling.
class DirectPoseDecoder final : public PoseDecoder {
 public:
  std::size_t encoded_dim() const override { return 6; }
  Pose decode(std::span<const double> encoded, const Pose& previous_pose_mmdeg) const override;
};

// Decode [x, y, z, ux, uy, uz, cos 4tau, sin 4tau] (`PoseUnitVectorTransform`): u is the body z-axis, tau the twist
// about it. The 90-degree mover symmetry leaves four candidates; the one with yaw nearest the previous yaw wins.
class UnitVectorPoseDecoder final : public PoseDecoder {
 public:
  explicit UnitVectorPoseDecoder(bool uz_from_tilt) : uz_from_tilt_(uz_from_tilt) {}
  std::size_t encoded_dim() const override { return 8; }
  Pose decode(std::span<const double> encoded, const Pose& previous_pose_mmdeg) const override;

 private:
  bool uz_from_tilt_;  // ignore the uz output; valid for tilt below 90 deg
};

// Run the network on the 50-sensor window under the mover; works for any M x N grid.
// Input: Hall counts in order [By, Bx, Bz] without coil field, as in training. The window offset converts
// the outputs to the global frame.
class NeuralPoseEstimator final : public PoseEstimator {
 public:
  NeuralPoseEstimator(const PlantModel& plant, std::unique_ptr<PoseNetwork> network, Normalization normalization,
                      std::unique_ptr<PoseDecoder> decoder);
  // The window follows `prior_mmdeg`; `initial_mmdeg` selects the yaw branch.
  Status estimate(std::span<const double> hall_counts, const Pose& prior_mmdeg, const Pose& initial_mmdeg,
                  Pose& pose_mmdeg) override;

 private:
  std::size_t hall_values_;
  SensorWindow window_;
  std::unique_ptr<PoseNetwork> network_;
  Normalization normalization_;
  std::unique_ptr<PoseDecoder> decoder_;
  std::vector<float> input_;
  std::vector<double> encoded_;
};

}  // namespace maglevcontrol
