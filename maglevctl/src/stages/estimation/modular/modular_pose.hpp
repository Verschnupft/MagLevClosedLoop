// A PoseEstimator with a PoseFilter ([estimator] name other than template, [filter] name). Start (port of
// MagLevClosedLoop `InitialPoseEstimator`): prior at the field-weighted centroid of all sensors, estimator twice (the
// second time around the first result), one run per cycle so that no cycle takes longer than the others; then the mean
// of the estimates over [estimator] start_frames (default 400) frames around that pose, each on the first one's yaw
// branch. The filter starts from the mean; until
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
    bool ready() const override { return started_; }
    Network* network() override { return estimator_->network(); }
    const Vec6* raw_pose() const override { return have_raw_ ? &raw_ : nullptr; }

private:
    bool start(const float* hall, std::string& err);
    void to_estimate(const Vec6& rate, Estimate& est);

    std::unique_ptr<PoseEstimator> estimator_;
    std::unique_ptr<PoseFilter> filter_;
    Grid g_;
    bool started_ = false;
    int start_frames_ = 400, start_count_ = 0;
    int start_pass_ = 0;     // estimator runs around the first pose so far: 0, 1, 2 = done
    Vec6 start_first_{}, start_sum_{};
    Vec6 raw_{};             // this cycle's estimate before the filter
    bool have_raw_ = false;
    Vec6 pose_{};            // last filtered pose, info frame (mm, deg)
};

}  // namespace mlc
