// The controller: filtered estimate -> desired wrench (world frame, N and N m, torque about the CoM).
// Position: PID per world axis + gravity. Attitude: PID on the rotation error, with separate gains for yaw (rotation
// about the mover's z axis) and roll / pitch. Gains per unit mass / inertia; wrench = mass / inertia x acceleration.
#pragma once
#include "apm4330.h"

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

// Pose -> filtered velocities. Every cycle, also before lift-off.
struct Estimate {
    float p[3] = {};                            // bottom-face centre, m, tile-centred
    float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};  // mover -> world; the quarter turn nearest the previous cycle's
    float vel[3] = {};                          // m/s
    float omega[3] = {};                        // rad/s, world frame
};

class EstimateFilter {
public:
    void configure(float dt, float alpha) { dt_ = dt; alpha_ = alpha; }
    void reset() { init_ = false; }
    void update(const float* p, const float* R, Estimate& e);

private:
    float dt_ = 0.00025f, alpha_ = 0.1f;
    bool init_ = false;
};

struct Reference {
    float p[3] = {};                            // m, tile-centred, bottom-face centre
    float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
};

class Controller {
public:
    void configure(const MoverParams& mp, float dt) { mp_ = mp; dt_ = dt; }
    void reset();
    void step(const Estimate& e, const Reference& r, const ControlParams& c, float* W);

private:
    MoverParams mp_;
    float dt_ = 0.00025f;
    float integ_[3] = {}, integ_rp_[3] = {}, integ_yaw_ = 0.f;
    bool ref_valid_ = false;
    float R_ref_prev_[9] = {}, omega_ref_[3] = {};
};

}  // namespace mlc
