#include "stages/estimation/modular/estimator/gauss_newton_pose.hpp"

#include <cmath>

#include "support/util/so3.hpp"

namespace mlc {

bool GaussNewtonPoseEstimator::configure(const Config& c, const Grid& g, std::string& err)
{
    g_ = g;
    iterations_ = (int)c.num("estimator.iterations", 1.f);
    start_iterations_ = (int)c.num("estimator.start_iterations", 4.f);
    if (iterations_ < 1 || start_iterations_ < 1) { err = "estimator.iterations, start_iterations must be >= 1"; return false; }
    gn_.configure(g.rows, g.cols);
    index_.resize(sensors_->count());
    return true;
}

bool GaussNewtonPoseEstimator::estimate(const float* hall, const Vec6& prior, Vec6& pose, bool& have, std::string&)
{
    double offset_mm[2];
    sensors_->select(prior[0], prior[1], index_.data(), offset_mm);
    float p[3] = {g_.x_m((float)prior[0]), g_.y_m((float)prior[1]), (float)(prior[2] * 0.001)}, R[9], angles[3];
    const float rpy[3] = {(float)prior[3], (float)prior[4], (float)prior[5]};
    euler_R(rpy, R);
    const double dx = prior[0] - last_[0], dy = prior[1] - last_[1], dz = prior[2] - last_[2];
    const bool track = tracking_ && dx * dx + dy * dy + dz * dz < 1.0;   // mm^2
    float chi2 = 0.f;
    have = gn_.iterate(hall, index_.data(), (int)index_.size(), track ? iterations_ : start_iterations_, p, R, chi2) &&
           chi2 <= GaussNewton::MAX_CHI2;
    if (have) {
        R_euler(R, angles);
        pose = {g_.x_mm(p[0]), g_.y_mm(p[1]), p[2] * 1000.0, angles[0], angles[1], angles[2]};
        for (int i = 0; i < 6; ++i) have = have && std::isfinite(pose[i]);
    }
    tracking_ = have;
    if (have) last_ = pose;
    return true;
}

}  // namespace mlc
