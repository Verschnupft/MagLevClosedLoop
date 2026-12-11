// [estimator] name = gauss_newton: the template's Gauss-Newton fit (APM4330 magnet model, field and gradient once per
// sensor package, 1/sigma^2 weights, CPU) as a pose estimator, from the prior (the filter's prediction) on the
// sensors of its SensorSelection ([sensors] name; the template uses nearest, count 24). As the template: 1 iteration
// while tracking (the prior within 1 mm of the last estimate), else 4 ([estimator] iterations, start_iterations).
// No estimate if a step fails or chi^2 per channel > 1000. Needs a [filter].
#pragma once

#include <memory>
#include <vector>

#include "support/util/gauss_newton.hpp"
#include "core/stages.hpp"

namespace mlc {

class GaussNewtonPoseEstimator : public PoseEstimator {
public:
    explicit GaussNewtonPoseEstimator(std::unique_ptr<SensorSelection> sensors) : sensors_(std::move(sensors)) {}
    bool configure(const Config& c, const Grid& g, std::string& err) override;
    bool estimate(const float* hall, const Vec6& prior, Vec6& pose, bool& have, std::string& err) override;

private:
    std::unique_ptr<SensorSelection> sensors_;
    GaussNewton gn_;
    Grid g_;
    int iterations_ = 1, start_iterations_ = 4;
    bool tracking_ = false;
    Vec6 last_{};
    std::vector<int> index_;
};

}  // namespace mlc
