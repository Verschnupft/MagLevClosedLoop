#include "stages/estimation/modular/filter/pose_filters.hpp"

#include <cmath>

namespace mlc {

static const double PI_D = 3.14159265358979323846;
static const double GRAVITY_Z = -9.81;   // m/s^2, world z, for the Kalman input
static const double MMDEG_TO_SI[6] = {1e-3, 1e-3, 1e-3, PI_D / 180.0, PI_D / 180.0, PI_D / 180.0};

static double floor_remainder(double value, double divisor) { return value - divisor * std::floor(value / divisor); }
static double wrap_deg(double a) { return floor_remainder(a + 180.0, 360.0) - 180.0; }

typedef double Mat3[3][3];

static void euler_matrix(double roll_deg, double pitch_deg, double yaw_deg, Mat3 r)
{
    const double cr = std::cos(roll_deg * PI_D / 180.0), sr = std::sin(roll_deg * PI_D / 180.0);
    const double cp = std::cos(pitch_deg * PI_D / 180.0), sp = std::sin(pitch_deg * PI_D / 180.0);
    const double cy = std::cos(yaw_deg * PI_D / 180.0), sy = std::sin(yaw_deg * PI_D / 180.0);
    const Mat3 m = {{cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr},
                    {sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr},
                    {-sp, cp * sr, cp * cr}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r[i][j] = m[i][j];
}

Vec6 align_yaw_branch(const Vec6& pose, double reference_yaw_deg)
{
    const double k = std::nearbyint((reference_yaw_deg - pose[5]) / 90.0);   // half to even, as torch.round
    Mat3 a, b, r = {};
    euler_matrix(pose[3], pose[4], pose[5], a);
    euler_matrix(0.0, 0.0, 90.0 * k, b);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int l = 0; l < 3; ++l) r[i][j] += a[i][l] * b[l][j];
    Vec6 out = pose;
    out[3] = std::atan2(r[2][1], r[2][2]) * 180.0 / PI_D;
    out[4] = std::atan2(-r[2][0], std::hypot(r[0][0], r[1][0])) * 180.0 / PI_D;
    out[5] = pose[5] + 90.0 * k;
    out[5] += wrap_deg(std::atan2(r[1][0], r[0][0]) * 180.0 / PI_D - out[5]);
    return out;
}

// ── low-pass difference ──────────────────────────────────────────────────────────────────────────────────────────────
bool LowPassFilter::configure(const Config& c, const MoverParams&, const double*, std::string& err)
{
    double cutoff_rad_s[6];
    if (!c.numbers("filter.cutoff_rad_s", cutoff_rad_s, 6)) { err = "filter.cutoff_rad_s needs 6 values"; return false; }
    for (int i = 0; i < 6; ++i) alpha_[i] = 1.0 - std::exp(-cutoff_rad_s[i] * dt_);   // pole of the continuous low-pass
    return true;
}

void LowPassFilter::reset(const Vec6& pose)
{
    pose_ = pose;
    rate_ = Vec6{};
    cycles_since_estimate_ = 0;
    started_ = false;
}

void LowPassFilter::update(const Vec6* pose, Vec6& pose_out, Vec6& rate_out)
{
    ++cycles_since_estimate_;
    if (pose) {
        // on the same yaw branch the estimate stays unchanged (the alignment recomputes roll and pitch)
        const bool same_branch = std::nearbyint((pose_[5] - (*pose)[5]) / 90.0) == 0.0;
        const Vec6 aligned = same_branch ? *pose : align_yaw_branch(*pose, pose_[5]);
        if (started_) {   // the first estimate after a reset only sets the pose
            const double elapsed = cycles_since_estimate_ * dt_;
            for (int i = 0; i < 6; ++i) {
                double difference = aligned[i] - pose_[i];
                if (i == 3 || i == 4) difference = wrap_deg(difference);
                rate_[i] += alpha_[i] * (difference / elapsed - rate_[i]);
            }
        }
        pose_ = aligned;
        cycles_since_estimate_ = 0;
        started_ = true;
    }
    pose_out = pose_;
    rate_out = rate_;
}

// ── Kalman ───────────────────────────────────────────────────────────────────────────────────────────────────────────
bool KalmanFilter::configure(const Config& c, const MoverParams& mp, const double* loop_bandwidth_rad_s,
                             std::string& err)
{
    KalmanParams params;
    double ratio[6];
    if (!c.numbers("filter.bandwidth_ratio", ratio, 6) ||
        !c.numbers("filter.measurement_std", params.measurement_std, 6) ||
        !c.numbers("filter.initial_rate_std", params.initial_rate_std, 6) ||
        !c.numbers("filter.initial_acceleration_std", params.initial_acceleration_std, 6)) {
        err = "filter.bandwidth_ratio, measurement_std, initial_rate_std, initial_acceleration_std need 6 values each";
        return false;
    }
    for (int a = 0; a < 6; ++a) {
        const double omega = ratio[a] * loop_bandwidth_rad_s[a];
        if (!(omega > 0.0)) { err = "filter.bandwidth_ratio and the controller's bandwidth must be > 0"; return false; }
        params.process_psd[a] = params.measurement_std[a] * params.measurement_std[a] * DT * std::pow(omega, 6);
    }
    params.control_input = c.num("filter.control_input", 1.f) != 0.f;
    params.mass = mp.mass;
    for (int i = 0; i < 3; ++i) params.inertia[i] = mp.inertia[i];
    params.gravity_z = GRAVITY_Z;
    p_ = params;
    const double t = DT, t2 = t * t, t3 = t2 * t, t4 = t3 * t, t5 = t4 * t;
    g_ = {t2 / 2, t, 0.0};
    f_ = {{{1, t, t2 / 2}, {0, 1, t}, {0, 0, 1}}};
    const M3 q = {{{t5 / 20, t4 / 8, t3 / 6}, {t4 / 8, t3 / 3, t2 / 2}, {t3 / 6, t2 / 2, t}}};
    for (int a = 0; a < 6; ++a) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) q_[a][i][j] = params.process_psd[a] * q[i][j];
        r_[a] = params.measurement_std[a] * params.measurement_std[a];
        initial_variance_[a] = {r_[a], params.initial_rate_std[a] * params.initial_rate_std[a],
                                params.initial_acceleration_std[a] * params.initial_acceleration_std[a]};
    }
    return true;
}

void KalmanFilter::reset(const Vec6& pose)
{
    for (int a = 0; a < 6; ++a) x_[a] = {pose[a] * MMDEG_TO_SI[a], 0.0, 0.0};
    started_ = false;
}

Vec6 KalmanFilter::predict(const double* w)
{
    double u[6] = {};   // known acceleration, m/s^2 and rad/s^2
    if (p_.control_input && w) {
        for (int i = 0; i < 3; ++i) {
            u[i] = w[i] / p_.mass;
            u[3 + i] = w[3 + i] / p_.inertia[i];   // the torque is about the CoM already
        }
        u[2] += p_.gravity_z;
    }
    if (started_) {
        for (int a = 0; a < 6; ++a) {
            V3 x{};
            M3 fp{}, cov{};
            for (int i = 0; i < 3; ++i)
                for (int k = 0; k < 3; ++k) {
                    x[i] += f_[i][k] * x_[a][k];
                    for (int j = 0; j < 3; ++j) fp[i][j] += f_[i][k] * cov_[a][k][j];
                }
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    cov[i][j] = q_[a][i][j];
                    for (int k = 0; k < 3; ++k) cov[i][j] += fp[i][k] * f_[j][k];
                }
            for (int i = 0; i < 3; ++i) x[i] += g_[i] * u[a];
            x_[a] = x;
            cov_[a] = cov;
        }
    }
    Vec6 pose;
    for (int a = 0; a < 6; ++a) pose[a] = x_[a][0] / MMDEG_TO_SI[a];
    return pose;
}

void KalmanFilter::update(const Vec6* pose, Vec6& pose_out, Vec6& rate_out)
{
    if (pose) {
        const Vec6 aligned = align_yaw_branch(*pose, x_[5][0] / MMDEG_TO_SI[5]);
        for (int a = 0; a < 6; ++a) {
            const double z = aligned[a] * MMDEG_TO_SI[a];
            V3& x = x_[a];
            M3& cov = cov_[a];
            if (!started_) {
                x[0] = z;
                cov = M3{};
                for (int i = 0; i < 3; ++i) cov[i][i] = initial_variance_[a][i];
                continue;
            }
            double innovation = z - x[0];
            if (a == 3 || a == 4) innovation = floor_remainder(innovation + PI_D, 2 * PI_D) - PI_D;
            V3 gain{};
            for (int i = 0; i < 3; ++i) gain[i] = cov[i][0] / (cov[0][0] + r_[a]);
            for (int i = 0; i < 3; ++i) x[i] += gain[i] * innovation;
            // Joseph form with A = I - K H, H = [1, 0, 0]
            M3 m{}, mc{}, updated{};
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) m[i][j] = (i == j ? 1.0 : 0.0) - (j == 0 ? gain[i] : 0.0);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    for (int k = 0; k < 3; ++k) mc[i][j] += m[i][k] * cov[k][j];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    updated[i][j] = r_[a] * gain[i] * gain[j];
                    for (int k = 0; k < 3; ++k) updated[i][j] += mc[i][k] * m[j][k];
                }
            cov = updated;
        }
        started_ = true;
    }
    for (int a = 0; a < 6; ++a) {
        pose_out[a] = x_[a][0] / MMDEG_TO_SI[a];
        rate_out[a] = x_[a][1] / MMDEG_TO_SI[a];
    }
}

}  // namespace mlc
