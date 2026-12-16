#include "stages/estimation/modular/modular_pose.hpp"

#include <cmath>

#include "stages/estimation/modular/filter/pose_filters.hpp"   // align_yaw_branch
#include "support/util/so3.hpp"

#include "third_party/nc/single_tile_sensors.h"

namespace mlc {

bool ModularPoseEstimation::configure(const Config& c, const Grid& g, std::string& err)
{
    g_ = g;
    start_frames_ = (int)c.num("estimator.start_frames", 400.f);
    if (start_frames_ < 1) { err = "estimator.start_frames must be >= 1"; return false; }
    return true;
}

bool ModularPoseEstimation::update(const float* hall, const double* wrench, Estimate& est, std::string& err)
{
    have_raw_ = false;
    if (!started_) {
        if (!start(hall, err)) return false;
        to_estimate(Vec6{}, est);
        return true;
    }
    filter_->predict(wrench);
    Vec6 e;
    bool have = false;
    if (!estimator_->estimate(hall, pose_, e, have, err)) return false;
    raw_ = e;
    have_raw_ = have;
    Vec6 rate;
    filter_->update(have ? &e : nullptr, pose_, rate);
    to_estimate(rate, est);
    return true;
}

bool ModularPoseEstimation::start(const float* hall, std::string& err)
{
    Vec6 e;
    bool have = false;
    if (start_pass_ == 0) {   // first run: around the field-weighted centroid
        double weight = 0.0, x = 0.0, y = 0.0;
        for (int t = 0; t < g_.tiles(); ++t) {
            const double cx = ((t % g_.cols) + 0.5) * TILE_MM, cy = (g_.rows - t / g_.cols - 0.5) * TILE_MM;
            for (int s = 0; s < (int)GK_N_SENSORS; ++s) {
                const float* b = hall + HALL_PER_TILE * t + 3 * s;
                const double magnitude = std::sqrt((double)b[0] * b[0] + (double)b[1] * b[1] + (double)b[2] * b[2]);
                weight += magnitude;
                x += magnitude * (cx + GK_SENSOR_XY[2 * s] * 1000.0);
                y += magnitude * (cy + GK_SENSOR_XY[2 * s + 1] * 1000.0);
            }
        }
        if (!(weight > 0.0)) return true;   // no field: no mover yet
        const Vec6 guess = {x / weight, y / weight, 0.0, 0.0, 0.0, 0.0};
        if (!estimator_->estimate(hall, guess, e, have, err)) return false;
        if (have) { start_first_ = e; start_pass_ = 1; }
        return true;
    }
    if (!estimator_->estimate(hall, start_first_, e, have, err)) return false;
    if (start_pass_ == 1) {   // second run: around the first result
        start_pass_ = have ? 2 : 0;
        if (have) { start_first_ = e; start_sum_ = Vec6{}; }
        return true;
    }
    raw_ = e;
    have_raw_ = have;
    if (!have) return true;
    e = align_yaw_branch(e, start_first_[5]);
    for (int i = 0; i < 6; ++i) start_sum_[i] += e[i];
    ++start_count_;
    for (int i = 0; i < 6; ++i) pose_[i] = start_sum_[i] / start_count_;
    if (start_count_ >= start_frames_) {
        filter_->reset(pose_);
        started_ = true;
    }
    return true;
}

// filtered pose -> Estimate: p (m, array frame), R, velocity, world angular velocity from the Euler rates
void ModularPoseEstimation::to_estimate(const Vec6& rate, Estimate& est)
{
    const Vec6& q = pose_;
    est.p[0] = g_.x_m((float)q[0]);
    est.p[1] = g_.y_m((float)q[1]);
    est.p[2] = (float)(q[2] * 0.001);
    const float rpy[3] = {(float)q[3], (float)q[4], (float)q[5]};
    euler_R(rpy, est.R);
    const double d2r = 3.14159265358979323846 / 180.0;
    const double cp = std::cos(q[4] * d2r), sp = std::sin(q[4] * d2r), cy = std::cos(q[5] * d2r), sy = std::sin(q[5] * d2r);
    const double dr = rate[3] * d2r, dp = rate[4] * d2r, dy = rate[5] * d2r;
    for (int i = 0; i < 3; ++i) est.vel[i] = (float)(rate[i] * 0.001);
    est.omega[0] = (float)(cy * cp * dr - sy * dp);
    est.omega[1] = (float)(sy * cp * dr + cy * dp);
    est.omega[2] = (float)(-sp * dr + dy);
}

}  // namespace mlc
