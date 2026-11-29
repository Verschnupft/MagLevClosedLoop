#include "maglevcontrol/estimation/neural.hpp"

#include <algorithm>
#include <cmath>

#include "maglevcontrol/rotation.hpp"

namespace maglevcontrol {
namespace {

float activate(float x, Activation activation) {
  switch (activation) {
    case Activation::kIdentity: return x;
    case Activation::kRelu: return std::max(x, 0.0f);
    case Activation::kGelu: return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f));  // exact, as torch
    case Activation::kSilu: return x / (1.0f + std::exp(-x));
    case Activation::kElu: return x > 0.0f ? x : std::expm1(x);
    case Activation::kTanh: return std::tanh(x);
    case Activation::kLeakyRelu: return x > 0.0f ? x : 0.01f * x;
  }
  return x;
}

}  // namespace

MlpNetwork::MlpNetwork(std::vector<DenseLayer> layers) : layers_(std::move(layers)) {
  if (!require(!layers_.empty(), "network has no layers")) return;
  std::size_t width = 0;
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    const auto& layer = layers_[i];
    require(layer.in_dim > 0 && layer.out_dim > 0, "layer dimensions must be positive");
    require(layer.weights.size() == layer.in_dim * layer.out_dim && layer.bias.size() == layer.out_dim,
            "layer weights do not match its dimensions");
    require(i == 0 || layer.in_dim == layers_[i - 1].out_dim, "layer dimensions do not chain");
    width = std::max(width, layer.out_dim);
  }
  buffer_a_.resize(width);
  buffer_b_.resize(width);
}

Status MlpNetwork::forward(std::span<const float> input, std::span<const float>& output) {
  if (!status_.ok()) return status_;
  if (input.size() != input_dim()) return {StatusCode::kInvalidArgument, "network input has the wrong size"};
  const float* x = input.data();
  float* out = buffer_a_.data();
  for (const auto& layer : layers_) {
    for (std::size_t o = 0; o < layer.out_dim; ++o) {
      const float* row = layer.weights.data() + o * layer.in_dim;
      float sum = 0.0f;
      for (std::size_t i = 0; i < layer.in_dim; ++i) sum += row[i] * x[i];
      out[o] = activate(sum + layer.bias[o], layer.activation);
    }
    x = out;
    out = out == buffer_a_.data() ? buffer_b_.data() : buffer_a_.data();
  }
  output = {x, output_dim()};
  return {};
}

Pose DirectPoseDecoder::decode(std::span<const double> encoded, const Pose&) const {
  return {encoded[0], encoded[1], encoded[2], encoded[3], encoded[4], encoded[5]};
}

Pose UnitVectorPoseDecoder::decode(std::span<const double> encoded, const Pose& previous_pose_mmdeg) const {
  Vec3 u = {encoded[3], encoded[4], encoded[5]};
  if (uz_from_tilt_) u[2] = std::sqrt(std::max(1.0 - u[0] * u[0] - u[1] * u[1], 0.0));
  const double norm = std::max(std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]), 1e-8);
  for (double& value : u) value /= norm;
  // Shortest-arc rotation from e_z to u (undefined for u = -e_z, an upside-down mover).
  const double w = 1.0 / std::max(1.0 + u[2], 1e-12);
  const Mat3 swing = {{{1.0 - u[0] * u[0] * w, -u[0] * u[1] * w, u[0]},
                       {-u[0] * u[1] * w, 1.0 - u[1] * u[1] * w, u[1]},
                       {-u[0], -u[1], u[2]}}};
  const double tau_deg = rad_to_deg(std::atan2(encoded[7], encoded[6]) / 4.0);
  Vec3 best_angles{};
  double best_step = 0.0;
  for (int k = 0; k < 4; ++k) {
    const Vec3 angles = zyx_euler_deg(multiply(swing, euler_deg_to_rotation_matrix(0.0, 0.0, tau_deg + 90.0 * k)));
    const double yaw_step = wrap_deg(angles[2] - previous_pose_mmdeg[5]);
    if (k == 0 || std::abs(yaw_step) < std::abs(best_step)) {
      best_angles = angles;
      best_step = yaw_step;
    }
  }
  return {encoded[0], encoded[1], encoded[2], best_angles[0], best_angles[1], previous_pose_mmdeg[5] + best_step};
}

NeuralPoseEstimator::NeuralPoseEstimator(const PlantModel& plant, std::unique_ptr<PoseNetwork> network,
                                         Normalization normalization,
                                         std::unique_ptr<PoseDecoder> decoder)
    : hall_values_(plant.sensor_positions_m.size() * 3),
      window_(plant),
      network_(std::move(network)), normalization_(std::move(normalization)), decoder_(std::move(decoder)) {
  if (!require(window_.status()) || !require(network_ != nullptr, "network is required") ||
      !require(network_->status()))
    return;
  const std::size_t inputs = kSensorsPerTile * 3, outputs = network_->output_dim();
  require(network_->input_dim() == inputs, "network must take the 150 window values");
  require(normalization_.input_mean.size() == inputs && normalization_.input_std.size() == inputs &&
              normalization_.output_mean.size() == outputs && normalization_.output_std.size() == outputs,
          "normalization does not match the network");
  const auto positive = [](float value) { return std::isfinite(value) && value > 0.0f; };
  require(std::all_of(normalization_.input_std.begin(), normalization_.input_std.end(), positive),
          "input standard deviations must be positive");
  require(decoder_ != nullptr && decoder_->encoded_dim() == outputs, "decoder does not match the network");
  input_.resize(inputs);
  encoded_.resize(outputs);
}

Status NeuralPoseEstimator::estimate(std::span<const double> hall_counts, const Pose& prior_mmdeg,
                                     const Pose& initial_mmdeg, Pose& pose_mmdeg) {
  if (!status_.ok()) return status_;
  if (hall_counts.size() != hall_values_) return {StatusCode::kInvalidArgument, "Hall data size does not match the grid"};
  const SensorWindow::Selection window = window_.select(prior_mmdeg[0], prior_mmdeg[1]);
  for (std::size_t s = 0; s < kSensorsPerTile; ++s)
    for (std::size_t k = 0; k < 3; ++k) {
      const std::size_t i = 3 * s + k;
      input_[i] = (static_cast<float>(hall_counts[3 * window.indices[s] + k]) - normalization_.input_mean[i]) /
                  normalization_.input_std[i];
    }
  std::span<const float> output;
  if (const Status forwarded = network_->forward(input_, output); !forwarded.ok()) return forwarded;
  for (std::size_t i = 0; i < encoded_.size(); ++i)
    encoded_[i] = static_cast<double>(output[i] * normalization_.output_std[i] + normalization_.output_mean[i]);
  pose_mmdeg = decoder_->decode(encoded_, initial_mmdeg);
  pose_mmdeg[0] += window.offset_mm[0];
  pose_mmdeg[1] += window.offset_mm[1];
  return {};
}

}  // namespace maglevcontrol
