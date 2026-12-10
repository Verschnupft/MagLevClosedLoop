#include "controller.hpp"

#include <cmath>

#include "so3.hpp"

namespace mlc {

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

static const float MAX_SPEED = 1.0f;    // m/s: finite differences above this are clipped (outlier guard)
static const float MAX_RATE = 20.0f;    // rad/s: the same for rotation

// angular velocity of R_prev -> R_new over dt (world frame), clipped, into an EMA
static void rate_filter(const float* R_new, const float* R_prev, float dt, float alpha, float* omega)
{
    float E[9], v[3];
    mul_abt(R_new, R_prev, E);
    vee_skew(E, v);
    for (int i = 0; i < 3; ++i) omega[i] += alpha * (clampf(v[i] / dt, -MAX_RATE, MAX_RATE) - omega[i]);
}

void EstimateFilter::update(const float* p, const float* R_in, Estimate& e)
{
    float R[9];
    for (int i = 0; i < 9; ++i) R[i] = R_in[i];
    if (!init_) {
        for (int i = 0; i < 3; ++i) { e.p[i] = p[i]; e.vel[i] = e.omega[i] = 0.f; }
        for (int i = 0; i < 9; ++i) e.R[i] = R[i];
        init_ = true;
    }
    for (int i = 0; i < 3; ++i) {
        const float v = clampf((p[i] - e.p[i]) / dt_, -MAX_SPEED, MAX_SPEED);
        e.vel[i] += alpha_ * (v - e.vel[i]);
        e.p[i] = p[i];
    }
    nearest_quarter_turn(R, e.R);   // continuous attitude across the 90 deg symmetry
    rate_filter(R, e.R, dt_, alpha_, e.omega);
    for (int i = 0; i < 9; ++i) e.R[i] = R[i];
}

bool PidController::configure(const Config& c, const MoverParams& mp, std::string& err)
{
    auto gains = [&](const char* name, AxisGains& g) {
        const std::string k = std::string("control.") + name;
        g.kp = c.num(k + "_kp", g.kp);
        g.kd = c.num(k + "_kd", g.kd);
        g.ki = c.num(k + "_ki", g.ki);
        g.imax = c.num(k + "_imax", g.imax);
    };
    gains("xy", c_.xy); gains("z", c_.z); gains("roll_pitch", c_.roll_pitch); gains("yaw", c_.yaw);
    mp_ = mp;
    dt_ = DT;
    return true;
}

void PidController::reset()
{
    for (int i = 0; i < 3; ++i) integ_[i] = integ_rp_[i] = omega_ref_[i] = 0.f;
    integ_yaw_ = 0.f;
    ref_valid_ = false;
}

void PidController::step(const Estimate& e, const Reference& r, float* W)
{
    const ControlParams& c = c_;
    const float dt = dt_;
    // position: PID per world axis, + gravity
    for (int i = 0; i < 3; ++i) {
        const AxisGains& g = i < 2 ? c.xy : c.z;
        const float err = r.p[i] - e.p[i];
        integ_[i] = clampf(integ_[i] + g.ki * err * dt, -g.imax, g.imax);
        W[i] = mp_.mass * (g.kp * err - g.kd * e.vel[i] + integ_[i]);
    }
    W[2] += mp_.mass * c.gravity;

    // reference angular velocity (same filter as the estimate's)
    if (!ref_valid_) {
        for (int i = 0; i < 9; ++i) R_ref_prev_[i] = r.R[i];
        ref_valid_ = true;
    }
    rate_filter(r.R, R_ref_prev_, dt, c.deriv_alpha, omega_ref_);
    for (int i = 0; i < 9; ++i) R_ref_prev_[i] = r.R[i];

    // attitude: error rotation from the estimate (its quarter turn nearest the reference) to the reference, split into
    // the part about the mover's z axis (yaw gains) and the rest (roll / pitch gains)
    float Rm[9], E[9], err[3];
    for (int i = 0; i < 9; ++i) Rm[i] = e.R[i];
    nearest_quarter_turn(Rm, r.R);
    mul_abt(r.R, Rm, E);
    vee_skew(E, err);
    const float uz[3] = {Rm[2], Rm[5], Rm[8]};
    float de[3];
    for (int i = 0; i < 3; ++i) de[i] = omega_ref_[i] - e.omega[i];
    const float e_yaw = err[0] * uz[0] + err[1] * uz[1] + err[2] * uz[2];
    const float de_yaw = de[0] * uz[0] + de[1] * uz[1] + de[2] * uz[2];
    integ_yaw_ = clampf(integ_yaw_ + c.yaw.ki * e_yaw * dt, -c.yaw.imax, c.yaw.imax);
    const float a_yaw = c.yaw.kp * e_yaw + c.yaw.kd * de_yaw + integ_yaw_;
    float alpha[3];
    for (int i = 0; i < 3; ++i) {
        const float e_rp = err[i] - e_yaw * uz[i], de_rp = de[i] - de_yaw * uz[i];
        integ_rp_[i] = clampf(integ_rp_[i] + c.roll_pitch.ki * e_rp * dt, -c.roll_pitch.imax, c.roll_pitch.imax);
        alpha[i] = c.roll_pitch.kp * e_rp + c.roll_pitch.kd * de_rp + integ_rp_[i] + a_yaw * uz[i];
    }
    // torque = R diag(I) R^T alpha
    float b[3];
    for (int k = 0; k < 3; ++k) b[k] = mp_.inertia[k] * (Rm[k] * alpha[0] + Rm[3 + k] * alpha[1] + Rm[6 + k] * alpha[2]);
    for (int i = 0; i < 3; ++i) W[3 + i] = Rm[3 * i] * b[0] + Rm[3 * i + 1] * b[1] + Rm[3 * i + 2] * b[2];
}

}  // namespace mlc
