#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "maglevcontrol/estimation/neural.hpp"

namespace maglevcontrol {

enum class NetworkKind { kMlp, kGnn, kSetTransformer, kCnn };
// Hall window as an image (MagLevPoseEstimation `_hall_to_raster`): the 10 x 5 sensor rows as they are, or the
// staggered sensors on their 10 x 10 checkerboard with zeros between.
enum class CnnInputLayout { kStaggered10x5, kCheckerboardZero10x10 };

struct NetworkWeight {
  std::vector<std::int64_t> shape;
  std::vector<float> values;  // row-major
};

// Architecture and trained weights of a MagLevPoseEstimation `PoseModel`. Weight names are those of its PyTorch
// state_dict; layer counts and widths follow from the weights.
struct NetworkDescription {
  NetworkKind kind;
  Activation activation;   // hidden activation
  int num_heads;           // set transformer: attention heads
  bool layer_norm;         // GNN: LayerNorm after each message-passing layer
  bool residual;           // GNN: x + update instead of update
  CnnInputLayout cnn_layout;
  std::map<std::string, NetworkWeight> weights;
};

// `PoseNetwork` as a TensorRT engine in float32. TF32 is disabled, so the precision is that of the trained network.
// The engine is built from the description at construction (takes seconds). Each forward pass is one CUDA graph
// launch; input and output stay in mapped pinned host memory, so the graph has no copy nodes.
class TensorRtNetwork final : public PoseNetwork {
 public:
  explicit TensorRtNetwork(const NetworkDescription& description);
  ~TensorRtNetwork() override;
  TensorRtNetwork(const TensorRtNetwork&) = delete;
  TensorRtNetwork& operator=(const TensorRtNetwork&) = delete;

  std::size_t input_dim() const override { return kSensorsPerTile * 3; }
  std::size_t output_dim() const override { return output_dim_; }
  std::span<const float> forward(std::span<const float> input) override;

 private:
  struct Engine;  // TensorRT and CUDA resources; keeps their types out of this header

  std::unique_ptr<Engine> engine_;
  std::size_t output_dim_ = 0;
};

}  // namespace maglevcontrol
