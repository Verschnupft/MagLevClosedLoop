// Pose network: an ONNX network (Network: TensorRT or ONNX Runtime) with the APM4330 pose output
// [x, y, z (m), uz (3), cos 4 yaw, sin 4 yaw] decoded to p, R (prm::features8_to_pose; yaw in (-45, 45] deg, the
// 90-degree branch is chosen by the user). Normalisation is inside the ONNX model. Metadata (ONNX metadata_props),
// e.g. "sensor_selection": the sensor selection the network was trained on.
#pragma once

#include <map>
#include <string>

#include "support/network/network.hpp"

namespace mlc {

class PoseNetwork {
public:
    // Not real-time. False if the file cannot be loaded or does not give 8 outputs.
    bool load(const std::string& onnx_path, const std::string& backend, bool cuda_graph, std::string& err);
    unsigned in_size() const { return net_.in_size(); }
    std::string metadata(const std::string& key) const;   // "" if missing
    // p (m, the network's frame), R (mover -> world, row-major). False on a network error (err).
    bool infer(const float* in, float* p, float* R, std::string& err);
    Network& raw() { return net_; }   // the 8 outputs, for mlc_network_infer

private:
    Network net_;
    std::map<std::string, std::string> metadata_;
};

}  // namespace mlc
