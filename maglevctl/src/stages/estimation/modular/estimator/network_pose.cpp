#include "stages/estimation/modular/estimator/network_pose.hpp"

#include <cmath>

#include "support/util/so3.hpp"

namespace mlc {

bool NetworkPoseEstimator::configure(const Config& c, const Grid&, std::string& err)
{
    const std::string file = c.path("estimator.network");
    if (file.empty()) { err = "estimator.network missing"; return false; }
    if (!net_.load(file, c.str("estimator.backend", "tensorrt"), c.num("estimator.cuda_graph", 0.f) != 0.f, err)) {
        err = "estimator.network " + file + ": " + err;
        return false;
    }
    const std::string trained = net_.metadata("sensor_selection");
    if (trained != sensors_->name()) {
        err = "estimator.network " + file + " was trained on the sensor selection '" + trained + "', [sensors] name is '" +
              sensors_->name() + "'";
        return false;
    }
    const unsigned n = (unsigned)sensors_->count();
    if (net_.in_size() != 3 * n) {
        err = "estimator.network " + file + ": not " + std::to_string(3 * n) + " inputs (" + std::to_string(n) +
              " selected sensors)";
        return false;
    }
    index_.resize(n);
    in_.resize(3 * n);
    return true;
}

bool NetworkPoseEstimator::estimate(const float* hall, const Vec6& prior, Vec6& pose, bool& have, std::string& err)
{
    double offset_mm[2];
    sensors_->select(prior[0], prior[1], index_.data(), offset_mm);
    for (size_t s = 0; s < index_.size(); ++s)
        for (int k = 0; k < 3; ++k) in_[3 * s + k] = hall[3 * index_[s] + k];
    float p[3], R[9], angles[3];
    if (!net_.infer(in_.data(), p, R, err)) return false;   // p relative to the selection's origin
    R_euler(R, angles);
    pose = {p[0] * 1000.0 + offset_mm[0] + 0.5 * TILE_MM, p[1] * 1000.0 + offset_mm[1] + 0.5 * TILE_MM, p[2] * 1000.0,
            angles[0], angles[1], angles[2]};
    have = true;
    for (int i = 0; i < 6; ++i) have = have && std::isfinite(pose[i]);
    return true;
}

}  // namespace mlc
