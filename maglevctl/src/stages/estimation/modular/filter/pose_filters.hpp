// Pose filters (ports of MagLevClosedLoop `LowPassDifferenceFilter` and `LinearKalmanFilter`) on the pose
// [x, y, z (mm, info frame), roll, pitch, yaw (deg)]. [filter] name = low_pass | kalman, parameters in [filter].
#pragma once

#include "core/stages.hpp"

namespace mlc {

// [filter] name = low_pass: the estimate passes through; the velocity is the backward difference through a
// first-order low-pass per axis, cutoff_rad_s (6 values). The prediction is the last estimate.
class LowPassFilter : public PoseFilter {
public:
    bool configure(const Config& c, const MoverParams& mp, const double* loop_bandwidth_rad_s,
                   std::string& err) override;
    void reset(const Vec6& pose) override;
    Vec6 predict(const double*) override { return pose_; }
    void update(const Vec6* pose, Vec6& pose_out, Vec6& rate_out) override;

private:
    double dt_ = DT;
    Vec6 alpha_{}, pose_{}, rate_{};
    int cycles_since_estimate_ = 0;
    bool started_ = false;
};

// [filter] name = kalman: linear Kalman filter with a constant-acceleration model per axis (SI units inside),
// continuous white-noise Q, constant R, Joseph-form update; the first estimate sets the pose with covariance R. With
// control_input the prediction adds the acceleration of the wrench (F / m + g, torque / inertia; small angles).
// Q from the controller: the filter bandwidth is bandwidth_ratio (kappa) x the velocity-loop bandwidth omega_v of the
// controller, process_psd q = R dt (kappa omega_v)^6 (steady-state constant-acceleration filter, R = measurement_std^2).
// Keys (6 values each, SI): bandwidth_ratio, measurement_std, initial_rate_std, initial_acceleration_std;
// control_input (0 / 1, default 1).
struct KalmanParams {
    double process_psd[6];         // SI per axis (m or rad), from bandwidth_ratio
    double measurement_std[6];
    double initial_rate_std[6];
    double initial_acceleration_std[6];
    bool control_input;
    double mass;                   // kg
    double inertia[3];             // kg m^2
    double gravity_z;              // m/s^2, world z
};

class KalmanFilter : public PoseFilter {
public:
    bool configure(const Config& c, const MoverParams& mp, const double* loop_bandwidth_rad_s,
                   std::string& err) override;
    void reset(const Vec6& pose) override;
    Vec6 predict(const double* wrench) override;
    void update(const Vec6* pose, Vec6& pose_out, Vec6& rate_out) override;

private:
    typedef std::array<double, 3> V3;
    typedef std::array<V3, 3> M3;
    KalmanParams p_{};
    M3 f_{};
    V3 g_{};
    std::array<M3, 6> q_{}, cov_{};
    std::array<V3, 6> x_{}, initial_variance_{};
    Vec6 r_{};
    bool started_ = false;
};

// Moves the pose to the branch R Rz(k 90 deg) whose yaw is nearest reference_yaw_deg (roll and pitch change with it).
Vec6 align_yaw_branch(const Vec6& pose, double reference_yaw_deg);

}  // namespace mlc
