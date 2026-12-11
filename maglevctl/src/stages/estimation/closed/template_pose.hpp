// [estimator] name = template: the template's pose (Gauss-Newton fit on the 24 sensors nearest the mover, CPU, tracking
// from its own last pose; restart from the optional start network [network] file / backend / cuda_graph, else the
// last good pose or the tile centre) with its EMA velocity filter. Has its own filter: no [filter].
#pragma once

#include "stages/estimation/closed/estimate_filter.hpp"
#include "support/util/gauss_newton.hpp"
#include "support/network/pose_network.hpp"
#include "core/stages.hpp"

namespace mlc {

class TemplatePoseEstimation : public PoseEstimation {
public:
    bool configure(const Config& c, const Grid& g, std::string& err) override;
    bool update(const float* hall, const double* wrench, Estimate& est, std::string& err) override;
    void drives_off() override { efilt_.reset(); }
    const float* hold_position() const override { return last_p_; }
    Network* network() override { return have_net_ ? &net_.raw() : nullptr; }

private:
    bool estimate(const float* hall, float* p, float* R, std::string& err);

    Grid g_;
    GaussNewton gn_;
    PoseNetwork net_;
    bool have_net_ = false;
    bool have_pose_ = false;
    float last_p_[3] = {}, last_R_[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};   // last accepted pose (m, array frame)
    unsigned start_wait_ = 0;
    EstimateFilter efilt_;
};

}  // namespace mlc
