// [estimator] name = network: a pose network (PoseNetwork; input: 3 compensated Hall values per selected sensor, in
// the selection's order; output relative to the selection's origin). Keys: network (ONNX file), backend (tensorrt |
// cpu), cuda_graph (0 / 1). The sensors come from a SensorSelection ([sensors] name); it must be the one in the
// network's metadata "sensor_selection" (the one it was trained on).
#pragma once

#include <memory>
#include <vector>

#include "support/network/pose_network.hpp"
#include "core/stages.hpp"

namespace mlc {

class NetworkPoseEstimator : public PoseEstimator {
public:
    explicit NetworkPoseEstimator(std::unique_ptr<SensorSelection> sensors) : sensors_(std::move(sensors)) {}
    bool configure(const Config& c, const Grid& g, std::string& err) override;
    bool estimate(const float* hall, const Vec6& prior, Vec6& pose, bool& have, std::string& err) override;
    Network* network() override { return &net_.raw(); }

private:
    std::unique_ptr<SensorSelection> sensors_;
    PoseNetwork net_;
    std::vector<int> index_;
    std::vector<float> in_;
};

}  // namespace mlc
