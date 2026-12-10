// Pose network from an ONNX file: TensorRT (GPU) or ONNX Runtime (CPU, one thread). One input, one output, float32.
// load() is not real-time (TensorRT builds the engine on first use and stores it as <file>.onnx.plan).
#pragma once
#include <memory>
#include <string>

namespace mlc {

class NetworkImpl;

class Network {
public:
    Network();
    ~Network();
    // cuda_graph (TensorRT only): run the network as one recorded CUDA graph launch; load fails if that is not possible.
    bool load(const std::string& onnx_path, const std::string& backend /* "tensorrt" | "cpu" */, bool cuda_graph,
              std::string& err);
    bool infer(const float* in, float* out);
    unsigned in_size() const;
    unsigned out_size() const;
    const std::string& last_error() const { return err_; }

private:
    std::unique_ptr<NetworkImpl> impl_;
    std::string err_;
};

}  // namespace mlc
