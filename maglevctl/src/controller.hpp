// The controller: filtered estimate -> desired wrench (world frame, N and N m, torque about the CoM).
// Position: PID per world axis + gravity. Attitude: PID on the rotation error, with separate gains for yaw (rotation
// about the mover's z axis) and roll / pitch. Gains per unit mass / inertia; wrench = mass / inertia x acceleration.
#pragma once
#include "stages.hpp"

namespace mlc {

struct AxisGains {
    float kp, kd, ki, imax;   // 1/s^2, 1/s, 1/s^3, integral clamp (m/s^2 or rad/s^2)
};

struct ControlParams {
    AxisGains xy{10834.8f, 115.252f, 40738.2f, 5.10913f};   // configs/apm4330.ini [control]
    AxisGains z{10834.8f, 116.202f, 20369.4f, 10.2182f};
    AxisGains roll_pitch{9200.34f, 152.107f, 13800.5f, 327.122f};
    AxisGains yaw{5643.29f, 124.937f, 15575.5f, 329.252f};
    float gravity = 9.81f;
    float deriv_alpha = 0.1f;   // EMA coefficient of the velocity filters per cycle
};

// Pose -> filtered velocities (the template's EMA). Every cycle, also before lift-off.
class EstimateFilter {
public:
    void configure(float dt, float alpha) { dt_ = dt; alpha_ = alpha; }
    void reset() { init_ = false; }
    void update(const float* p, const float* R, Estimate& e);

private:
    float dt_ = 0.00025f, alpha_ = 0.1f;
    bool init_ = false;
};

// [controller] name = pid: the template's PID, gains from [control] (xy_kp, xy_kd, xy_ki, xy_imax, z_..., roll_pitch_...,
// yaw_...; defaults above). [control] feedforward = 1 (default 0): adds the reference acceleration, and the damping
// acts on the velocity error instead of the velocity.
class PidController : public Controller {
public:
    bool configure(const Config& c, const MoverParams& mp, std::string& err) override;
    void reset() override;
    void step(const Estimate& e, const Reference& r, float* W) override;

private:
    ControlParams c_;
    MoverParams mp_;
    float dt_ = 0.00025f;
    bool feedforward_ = false;
    float integ_[3] = {}, integ_rp_[3] = {}, integ_yaw_ = 0.f;
    bool ref_valid_ = false;
    float R_ref_prev_[9] = {}, omega_ref_[3] = {};
};

// [controller] name = imc: per-axis cascade (port of MagLevClosedLoop `CascadedPidController` with `imc_cascade_gains`):
// position P loop -> velocity -> velocity PI loop -> acceleration -> wrench (mass / inertia, + gravity). Gains per axis
// by internal model control for the plant m dv/dt = F - c v: closed velocity loop 1 / (lambda s + 1), position loop
// position_ratio times slower, integral time min(m / c, integral_ratio x lambda) (SIMC). Keys in [control] (6 values
// x, y, z, roll, pitch, yaw where 6): lambda_s, position_ratio, integral_ratio, damping (N s/m, N m s/rad),
// imax (integral clamp, m/s^2 or rad/s^2), feedforward (0 / 1: reference velocity and acceleration). Rotation on the
// world-frame rotation error vector (roll, pitch, yaw for small angles).
class ImcController : public Controller {
public:
    bool configure(const Config& c, const MoverParams& mp, std::string& err) override;
    void reset() override;
    void step(const Estimate& e, const Reference& r, float* W) override;

private:
    MoverParams mp_;
    bool feedforward_ = false;
    float gravity_ = 9.81f;
    float kpos_[6] = {}, kvel_[6] = {}, kint_[6] = {}, imax_[6] = {};   // 1/s, 1/s, 1/s^2 (per unit mass / inertia)
    float integ_[6] = {}, prev_err_[6] = {};
};

}  // namespace mlc
