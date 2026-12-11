// A PoseEstimator with a PoseFilter ([estimator] name other than template, [filter] name). Start (port of
// MagLevClosedLoop `InitialPoseEstimator`): first frame: prior at the field-weighted centroid of all sensors, estimator
// twice (the second time around the first result); then the mean of the estimates over [estimator] start_frames
// (default 400) frames around that pose, each on the first frame's yaw branch. The filter starts from the mean; until
// then the estimate is the running mean, at rest. Then per cycle: prediction -> estimate around the last filtered
// pose -> filter.
#pragma once

#include <memory>

#include "core/stages.hpp"

namespace mlc {

class ModularPoseEstimation : public PoseEstimation {
public:
    ModularPoseEstimation(std::unique_ptr<PoseEstimator> estimator, std::unique_ptr<PoseFilter> filter)
        : estimator_(std::move(estimator)), filter_(std::move(filter)) {}
    bool configure(const Config& c, const Grid& g, std::string& err) override;
    bool update(const float* hall, const double* wrench, Estimate& est, std::string& err) override;
    const float* hold_position() const override { return hold_p_; }
    Network* network() override { return estimator_->network(); }

private:
    bool start(const float* hall, std::string& err);
    void to_estimate(const Vec6& rate, Estimate& est);

    std::unique_ptr<PoseEstimator> estimator_;
    std::unique_ptr<PoseFilter> filter_;
    Grid g_;
    bool started_ = false;
    int start_frames_ = 400, start_count_ = 0;
    Vec6 start_first_{}, start_sum_{};
    Vec6 pose_{};            // last filtered pose, info frame (mm, deg)
    float hold_p_[3] = {};   // last estimate position, m, array frame
};

}  // namespace mlc
