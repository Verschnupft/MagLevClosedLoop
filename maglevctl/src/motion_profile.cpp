#include "motion_profile.hpp"

#include <algorithm>
#include <cmath>

namespace mlc {

bool MotionProfile::configure(const double* v, const double* a, const double* j, std::string& err)
{
    for (int i = 0; i < 6; ++i) {
        if (!(v[i] > 0.0 && a[i] > 0.0 && j[i] > 0.0)) { err = "motion limits must be > 0"; return false; }
        v_[i] = v[i]; a_[i] = a[i]; j_[i] = j[i];
    }
    return true;
}

void MotionProfile::reset(const double* pose)
{
    for (int i = 0; i < 6; ++i) { start_[i] = pose_[i] = pose[i]; delta_[i] = vel_[i] = acc_[i] = 0.0; }
    moving_ = false;
    t_ = duration_ = 0.0;
}

// rest-to-rest S-curve on s = 0..1 with the limits V, A, J of s: accelerating phase Ta (jerk +J for Tj, constant
// acceleration, jerk -J for Tj), cruise Tv, decelerating phase mirrored
static void accel_phase(double V, double A, double J, double& Tj, double& Ta)
{
    if (V * J >= A * A) { Tj = A / J; Ta = V / A + Tj; }
    else { Tj = std::sqrt(V / J); Ta = 2.0 * Tj; }
}

bool MotionProfile::move_to(const double* target)
{
    if (moving_) return false;
    double d[6], V = INFINITY, A = INFINITY, J = INFINITY;
    for (int i = 0; i < 6; ++i) { start_[i] = pose_[i]; d[i] = target[i] - pose_[i]; delta_[i] = d[i]; }
    const double planar = std::hypot(d[0], d[1]);
    const double dist[5] = {planar, std::fabs(d[2]), std::fabs(d[3]), std::fabs(d[4]), std::fabs(d[5])};
    const int axis[5] = {0, 2, 3, 4, 5};
    for (int g = 0; g < 5; ++g) {
        if (!(dist[g] > 1e-12)) continue;
        V = std::min(V, v_[axis[g]] / dist[g]);
        A = std::min(A, a_[axis[g]] / dist[g]);
        J = std::min(J, j_[axis[g]] / dist[g]);
    }
    if (!std::isfinite(V)) { for (int i = 0; i < 6; ++i) pose_[i] = target[i]; return true; }   // no move
    double Tj, Ta;
    accel_phase(V, A, J, Tj, Ta);
    if (V * Ta > 1.0) {   // too short to reach V: the largest peak velocity that fits
        double lo = 0.0, hi = V;
        for (int k = 0; k < 100; ++k) {
            const double mid = 0.5 * (lo + hi);
            accel_phase(mid, A, J, Tj, Ta);
            (mid * Ta > 1.0 ? hi : lo) = mid;
        }
        V = lo;
        accel_phase(V, A, J, Tj, Ta);
    }
    const double Tc = std::max(Ta - 2.0 * Tj, 0.0), Tv = std::max((1.0 - V * Ta) / V, 0.0);
    const double t[7] = {Tj, Tc, Tj, Tv, Tj, Tc, Tj}, jerk[7] = {J, 0.0, -J, 0.0, -J, 0.0, J};
    duration_ = 0.0;
    for (int k = 0; k < 7; ++k) { seg_t_[k] = t[k]; seg_j_[k] = jerk[k]; duration_ += t[k]; }
    t_ = 0.0;
    moving_ = true;
    return true;
}

void MotionProfile::evaluate()
{
    double s = 0.0, sv = 0.0, sa = 0.0;
    if (t_ >= duration_) { s = 1.0; moving_ = false; }
    else {
        double rest = t_;
        for (int k = 0; k < 7 && rest > 0.0; ++k) {
            const double dt = std::min(rest, seg_t_[k]), jk = seg_j_[k];
            s += sv * dt + sa * dt * dt / 2.0 + jk * dt * dt * dt / 6.0;
            sv += sa * dt + jk * dt * dt / 2.0;
            sa += jk * dt;
            rest -= dt;
        }
    }
    for (int i = 0; i < 6; ++i) {
        pose_[i] = s >= 1.0 ? start_[i] + delta_[i] : start_[i] + delta_[i] * s;
        vel_[i] = delta_[i] * sv;
        acc_[i] = delta_[i] * sa;
    }
}

bool MotionProfile::step(double dt)
{
    if (!moving_) return false;
    t_ += dt;
    evaluate();
    return moving_;
}

}  // namespace mlc
