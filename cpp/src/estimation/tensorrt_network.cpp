#include "maglevcontrol/estimation/tensorrt_network.hpp"

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <string>

namespace maglevcontrol {
namespace {

using nvinfer1::ITensor;

class Logger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity > Severity::kWARNING) return;
    const std::lock_guard lock(mutex_);
    if (severity <= Severity::kERROR) last_error_ = message;
    std::fprintf(stderr, "TensorRT: %s\n", message);
  }
  std::string last_error() {
    const std::lock_guard lock(mutex_);
    return last_error_;
  }

 private:
  std::mutex mutex_;
  std::string last_error_;
};

// Outlives every TensorRT object (required by TensorRT).
Logger& logger() {
  static Logger instance;
  return instance;
}

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

template <class T>
T& created(T* object, const char* what) {
  if (object == nullptr) throw std::runtime_error(std::string("TensorRT: ") + what + " failed: " + logger().last_error());
  return *object;
}

nvinfer1::Dims dims(std::initializer_list<std::int64_t> values) {
  nvinfer1::Dims result{};
  result.nbDims = static_cast<std::int32_t>(values.size());
  std::int32_t i = 0;
  for (const std::int64_t value : values) result.d[i++] = value;
  return result;
}

// Network definition of the MagLevPoseEstimation models, layer by layer as their PyTorch forward passes.
class Definition {
 public:
  Definition(nvinfer1::INetworkDefinition& network, const NetworkDescription& description)
      : net_(network), description_(description) {}

  ITensor& define(ITensor& input) {
    switch (description_.kind) {
      case NetworkKind::kMlp: return head(mlp(input));
      case NetworkKind::kGnn: return head(mean_over_sensors(gnn(sensor_tokens(input))));
      case NetworkKind::kSetTransformer: return head(mean_over_sensors(set_transformer(sensor_tokens(input))));
      case NetworkKind::kCnn: return head(cnn(input));
    }
    throw std::invalid_argument("unknown network kind");
  }

 private:
  bool has(const std::string& name) const { return description_.weights.contains(name); }
  const NetworkWeight& weight(const std::string& name) const {
    const auto found = description_.weights.find(name);
    if (found == description_.weights.end()) throw std::invalid_argument("network weight missing: " + name);
    return found->second;
  }

  // Constant with the values of `weight` and the given shape (same element count).
  ITensor& constant(const NetworkWeight& w, const nvinfer1::Dims& shape) {
    std::int64_t count = 1;
    for (std::int32_t i = 0; i < shape.nbDims; ++i) count *= shape.d[i];
    if (count != static_cast<std::int64_t>(w.values.size())) throw std::invalid_argument("network weight has the wrong size");
    const nvinfer1::Weights values{nvinfer1::DataType::kFLOAT, w.values.data(), count};
    return *created(net_.addConstant(shape, values), "constant").getOutput(0);
  }
  ITensor& constant(const NetworkWeight& w) {
    nvinfer1::Dims shape{};
    shape.nbDims = static_cast<std::int32_t>(w.shape.size());
    for (std::size_t i = 0; i < w.shape.size(); ++i) shape.d[i] = w.shape[i];
    return constant(w, shape);
  }
  ITensor& owned_constant(std::vector<std::int64_t> shape, std::vector<float> values) {
    owned_.push_back({std::move(shape), std::move(values)});  // TensorRT reads the values when the engine is built
    return constant(owned_.back());
  }

  ITensor& add(ITensor& a, ITensor& b) {
    return *created(net_.addElementWise(a, b, nvinfer1::ElementWiseOperation::kSUM), "add").getOutput(0);
  }
  ITensor& matmul(ITensor& a, ITensor& b, bool transpose_b = false) {
    const auto op_b = transpose_b ? nvinfer1::MatrixOperation::kTRANSPOSE : nvinfer1::MatrixOperation::kNONE;
    return *created(net_.addMatrixMultiply(a, nvinfer1::MatrixOperation::kNONE, b, op_b), "matmul").getOutput(0);
  }
  ITensor& concat(std::initializer_list<ITensor*> tensors, std::int32_t axis) {
    std::vector<ITensor*> inputs(tensors);
    auto& layer = created(net_.addConcatenation(inputs.data(), static_cast<std::int32_t>(inputs.size())), "concat");
    layer.setAxis(axis);
    return *layer.getOutput(0);
  }
  ITensor& shuffle(ITensor& x, const nvinfer1::Dims& shape, std::initializer_list<std::int32_t> transpose_after = {}) {
    auto& layer = created(net_.addShuffle(x), "shuffle");
    layer.setReshapeDimensions(shape);
    if (transpose_after.size() > 0) {
      nvinfer1::Permutation permutation{};
      std::int32_t i = 0;
      for (const std::int32_t axis : transpose_after) permutation.order[i++] = axis;
      layer.setSecondTranspose(permutation);
    }
    return *layer.getOutput(0);
  }
  ITensor& slice(ITensor& x, std::initializer_list<std::int64_t> start, std::initializer_list<std::int64_t> size) {
    nvinfer1::Dims stride = dims(size);
    for (std::int32_t i = 0; i < stride.nbDims; ++i) stride.d[i] = 1;
    return *created(net_.addSlice(x, dims(start), dims(size), stride), "slice").getOutput(0);
  }

  // torch.nn.Linear on (N, in): x W^T + b.
  ITensor& linear(ITensor& x, const std::string& weight_name, const std::string& bias_name) {
    const NetworkWeight& w = weight(weight_name);
    ITensor& y = matmul(x, constant(w), true);
    if (!has(bias_name)) return y;
    return add(y, constant(weight(bias_name), dims({1, w.shape.at(0)})));
  }
  ITensor& linear(ITensor& x, const std::string& prefix) { return linear(x, prefix + ".weight", prefix + ".bias"); }

  ITensor& activation(ITensor& x) {
    using nvinfer1::ActivationType;
    const auto apply = [&](ActivationType type) -> ITensor& {
      return *created(net_.addActivation(x, type), "activation").getOutput(0);
    };
    switch (description_.activation) {
      case Activation::kIdentity: return x;
      case Activation::kRelu: return apply(ActivationType::kRELU);
      case Activation::kGelu: return apply(ActivationType::kGELU_ERF);  // exact GELU, as torch
      case Activation::kTanh: return apply(ActivationType::kTANH);
      case Activation::kElu: return apply(ActivationType::kELU);
      case Activation::kLeakyRelu: {
        auto& layer = created(net_.addActivation(x, ActivationType::kLEAKY_RELU), "activation");
        layer.setAlpha(0.01f);
        return *layer.getOutput(0);
      }
      case Activation::kSilu: {
        ITensor& sigmoid = apply(ActivationType::kSIGMOID);
        return *created(net_.addElementWise(x, sigmoid, nvinfer1::ElementWiseOperation::kPROD), "silu").getOutput(0);
      }
    }
    throw std::invalid_argument("unknown activation");
  }

  // torch.nn.LayerNorm over the last axis (eps 1e-5) of a rank-2 tensor.
  ITensor& layer_norm(ITensor& x, const std::string& prefix) {
    const NetworkWeight& scale = weight(prefix + ".weight");
    const nvinfer1::Dims shape = dims({1, scale.shape.at(0)});
    auto& layer = created(net_.addNormalizationV2(x, constant(scale, shape), constant(weight(prefix + ".bias"), shape), 1u << 1),
                          "layer norm");
    layer.setEpsilon(1e-5f);
    return *layer.getOutput(0);
  }

  ITensor& mean_over_sensors(ITensor& nodes) {  // (50, D) -> (1, D)
    return *created(net_.addReduce(nodes, nvinfer1::ReduceOperation::kAVG, 1u << 0, true), "mean").getOutput(0);
  }

  // `_PoseHead`: translation and orientation heads on the same features, or one output head.
  ITensor& head(ITensor& features) {
    if (!has("head.translation.weight")) return linear(features, "head.output");
    return concat({&linear(features, "head.translation"), &linear(features, "head.orientation")}, 1);
  }

  ITensor& mlp(ITensor& input) {
    ITensor* x = &input;
    for (int i = 0; has("encoder.hidden_blocks." + std::to_string(i) + ".linear.weight"); ++i)
      x = &activation(linear(*x, "encoder.hidden_blocks." + std::to_string(i) + ".linear"));
    return *x;
  }

  // `_SensorEncoder` input: one token per sensor from [By, Bx, Bz, x, y] (standardized sensor coordinates).
  ITensor& sensor_tokens(ITensor& input) {
    ITensor& hall = shuffle(input, dims({50, 3}));
    return linear(concat({&hall, &constant(weight("encoder.sensor_xy"))}, 1), "encoder.input");
  }

  ITensor& gnn(ITensor& tokens) {
    ITensor& adjacency = constant(weight("encoder.adjacency"));
    ITensor* x = &tokens;
    for (int i = 0; has("encoder.layers." + std::to_string(i) + ".weight"); ++i) {
      const std::string index = std::to_string(i);
      ITensor& neighbors = matmul(adjacency, *x);
      ITensor* update = &linear(concat({x, &neighbors}, 1), "encoder.layers." + index);
      if (description_.layer_norm) update = &layer_norm(*update, "encoder.normalizations." + index);
      update = &activation(*update);
      x = description_.residual ? &add(*x, *update) : update;
    }
    return *x;
  }

  // torch.nn.TransformerEncoderLayer (post-norm, batch_first, eval).
  ITensor& set_transformer(ITensor& tokens) {
    ITensor* x = &tokens;
    for (int i = 0; has("encoder.layers.layers." + std::to_string(i) + ".linear1.weight"); ++i) {
      const std::string p = "encoder.layers.layers." + std::to_string(i) + ".";
      ITensor& attention = self_attention(*x, p + "self_attn.");
      x = &layer_norm(add(*x, attention), p + "norm1");
      ITensor& feedforward = linear(activation(linear(*x, p + "linear1")), p + "linear2");
      x = &layer_norm(add(*x, feedforward), p + "norm2");
    }
    return *x;
  }

  ITensor& self_attention(ITensor& x, const std::string& p) {
    const std::int64_t d = weight(p + "out_proj.weight").shape.at(0), heads = description_.num_heads;
    if (heads < 1 || d % heads != 0) throw std::invalid_argument("token width is not divisible by the head count");
    const std::int64_t head_dim = d / heads;
    ITensor& qkv = linear(x, p + "in_proj_weight", p + "in_proj_bias");  // (50, 3 d)
    const auto split = [&](std::int64_t part) -> ITensor& {  // (heads, 50, head_dim)
      return shuffle(slice(qkv, {0, part * d}, {50, d}), dims({50, heads, head_dim}), {1, 0, 2});
    };
    ITensor &q = split(0), &k = split(1), &v = split(2);
    ITensor& scale = owned_constant({1, 1, 1}, {static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)))});
    ITensor& scores = *created(net_.addElementWise(matmul(q, k, true), scale, nvinfer1::ElementWiseOperation::kPROD), "scale")
                           .getOutput(0);
    auto& softmax = created(net_.addSoftMax(scores), "softmax");
    softmax.setAxes(1u << 2);
    ITensor& attended = matmul(*softmax.getOutput(0), v);  // (heads, 50, head_dim)
    auto& merge = created(net_.addShuffle(attended), "merge heads");
    merge.setFirstTranspose(nvinfer1::Permutation{{1, 0, 2}});
    merge.setReshapeDimensions(dims({50, d}));
    return linear(*merge.getOutput(0), p + "out_proj");
  }

  ITensor& cnn(ITensor& input) {
    ITensor& hall = shuffle(input, dims({50, 3}));
    ITensor* x = nullptr;
    if (description_.cnn_layout == CnnInputLayout::kStaggered10x5) {
      x = &shuffle(hall, dims({1, 10, 5, 3}), {0, 3, 1, 2});
    } else {
      // Sensor (row, col) sits at raster column 2 col + row % 2; the other cells stay zero (an exact 0/1 product).
      std::vector<float> scatter(100 * 50, 0.0f);
      for (int row = 0; row < 10; ++row)
        for (int col = 0; col < 5; ++col) scatter[(row * 10 + 2 * col + row % 2) * 50 + row * 5 + col] = 1.0f;
      x = &shuffle(matmul(owned_constant({100, 50}, std::move(scatter)), hall), dims({1, 10, 10, 3}), {0, 3, 1, 2});
    }
    for (int i = 0; has("encoder.network." + std::to_string(i) + ".weight"); i += 2) {  // Conv2d, activation pairs
      const std::string p = "encoder.network." + std::to_string(i);
      const NetworkWeight& kernel = weight(p + ".weight");  // (out, in, kh, kw)
      const NetworkWeight& bias = weight(p + ".bias");
      const std::int64_t kh = kernel.shape.at(2), kw = kernel.shape.at(3);
      auto& conv = created(
          net_.addConvolutionNd(*x, kernel.shape.at(0), dims({kh, kw}),
                                {nvinfer1::DataType::kFLOAT, kernel.values.data(), static_cast<std::int64_t>(kernel.values.size())},
                                {nvinfer1::DataType::kFLOAT, bias.values.data(), static_cast<std::int64_t>(bias.values.size())}),
          "convolution");
      conv.setPaddingNd(dims({kh / 2, kw / 2}));
      x = &activation(*conv.getOutput(0));
    }
    // AdaptiveAvgPool2d(1) and flatten: (1, C, H, W) -> (1, C).
    return *created(net_.addReduce(*x, nvinfer1::ReduceOperation::kAVG, (1u << 2) | (1u << 3), false), "pool").getOutput(0);
  }

  nvinfer1::INetworkDefinition& net_;
  const NetworkDescription& description_;
  std::deque<NetworkWeight> owned_;  // stable addresses
};

constexpr const char* kInputName = "hall_window";
constexpr const char* kOutputName = "encoded_pose";

}  // namespace

struct TensorRtNetwork::Engine {
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  cudaStream_t stream = nullptr;
  cudaGraphExec_t graph = nullptr;
  float* host_input = nullptr;     // mapped pinned
  float* host_output = nullptr;    // mapped pinned
  float* device_input = nullptr;   // device view of host_input
  float* device_output = nullptr;  // device view of host_output

  ~Engine() {
    if (graph != nullptr) cudaGraphExecDestroy(graph);
    context.reset();
    engine.reset();
    runtime.reset();
    if (stream != nullptr) cudaStreamDestroy(stream);
    if (host_input != nullptr) cudaFreeHost(host_input);
    if (host_output != nullptr) cudaFreeHost(host_output);
  }
};

TensorRtNetwork::TensorRtNetwork(const NetworkDescription& description) : engine_(std::make_unique<Engine>()) {
  try {
    build(description);
  } catch (const std::exception& error) {
    device_error(error.what());
  }
}

Status TensorRtNetwork::device_error(const char* what) {
  error_ = what;
  status_ = {StatusCode::kDeviceError, error_.c_str()};
  return status_;
}

void TensorRtNetwork::build(const NetworkDescription& description) {
  std::unique_ptr<nvinfer1::IHostMemory> plan;
  {
    std::unique_ptr<nvinfer1::IBuilder> builder(&created(nvinfer1::createInferBuilder(logger()), "createInferBuilder"));
    std::unique_ptr<nvinfer1::INetworkDefinition> network(&created(builder->createNetworkV2(0), "createNetworkV2"));
    std::unique_ptr<nvinfer1::IBuilderConfig> config(&created(builder->createBuilderConfig(), "createBuilderConfig"));
    config->clearFlag(nvinfer1::BuilderFlag::kTF32);  // full float32 products, as the trained network
    ITensor& input = created(network->addInput(kInputName, nvinfer1::DataType::kFLOAT, dims({1, 150})), "addInput");
    Definition definition(*network, description);
    ITensor& output = definition.define(input);
    output.setName(kOutputName);
    network->markOutput(output);
    plan.reset(&created(builder->buildSerializedNetwork(*network, *config), "buildSerializedNetwork"));
  }
  Engine& e = *engine_;
  e.runtime.reset(&created(nvinfer1::createInferRuntime(logger()), "createInferRuntime"));
  e.engine.reset(&created(e.runtime->deserializeCudaEngine(plan->data(), plan->size()), "deserializeCudaEngine"));
  e.context.reset(&created(e.engine->createExecutionContext(), "createExecutionContext"));
  const nvinfer1::Dims output_shape = e.engine->getTensorShape(kOutputName);
  if (output_shape.nbDims != 2 || output_shape.d[0] != 1) throw std::runtime_error("unexpected network output shape");
  output_dim_ = static_cast<std::size_t>(output_shape.d[1]);

  check(cudaStreamCreateWithFlags(&e.stream, cudaStreamNonBlocking), "cudaStreamCreate");
  // Mapped pinned memory: the engine reads the window and writes the output over the bus, so the graph needs no copy
  // nodes (each costs more than a kernel launch).
  check(cudaHostAlloc(&e.host_input, input_dim() * sizeof(float), cudaHostAllocMapped), "cudaHostAlloc");
  check(cudaHostAlloc(&e.host_output, output_dim_ * sizeof(float), cudaHostAllocMapped), "cudaHostAlloc");
  check(cudaHostGetDevicePointer(&e.device_input, e.host_input, 0), "cudaHostGetDevicePointer");
  check(cudaHostGetDevicePointer(&e.device_output, e.host_output, 0), "cudaHostGetDevicePointer");
  std::memset(e.host_input, 0, input_dim() * sizeof(float));
  if (!e.context->setTensorAddress(kInputName, e.device_input) || !e.context->setTensorAddress(kOutputName, e.device_output))
    throw std::runtime_error("TensorRT: setTensorAddress failed: " + logger().last_error());

  const auto enqueue = [&] {
    if (!e.context->enqueueV3(e.stream)) throw std::runtime_error("TensorRT: enqueueV3 failed: " + logger().last_error());
  };
  enqueue();  // TensorRT needs one enqueue outside the capture (it finishes its lazy set-up there)
  check(cudaStreamSynchronize(e.stream), "TensorRT warm-up");
  cudaGraph_t graph = nullptr;
  check(cudaStreamBeginCapture(e.stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
  enqueue();
  check(cudaStreamEndCapture(e.stream, &graph), "cudaStreamEndCapture");
  const cudaError_t instantiated = cudaGraphInstantiate(&e.graph, graph, 0);
  cudaGraphDestroy(graph);
  check(instantiated, "cudaGraphInstantiate");
}

TensorRtNetwork::~TensorRtNetwork() = default;

Status TensorRtNetwork::forward(std::span<const float> input, std::span<const float>& output) {
  if (!status_.ok()) return status_;
  if (input.size() != input_dim()) return {StatusCode::kInvalidArgument, "network input has the wrong size"};
  Engine& e = *engine_;
  std::memcpy(e.host_input, input.data(), input.size() * sizeof(float));
  cudaError_t status = cudaGraphLaunch(e.graph, e.stream);
  // Busy-wait: lower and steadier latency than a blocking synchronize (the loop waits for the result anyway).
  if (status == cudaSuccess)
    while ((status = cudaStreamQuery(e.stream)) == cudaErrorNotReady) {
    }
  if (status != cudaSuccess) return device_error((std::string("TensorRT inference: ") + cudaGetErrorString(status)).c_str());
  output = {e.host_output, output_dim_};
  return {};
}

}  // namespace maglevcontrol
