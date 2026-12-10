// Point-to-point motion: a straight line in pose space from rest to rest with a jerk-limited (S-curve) velocity
// profile, as the Beckhoff TF5430 moves. All axes start and stop together; each stays within its maximum velocity,
// acceleration and jerk (x and y: the magnitude of the planar vector, with the x limits). Short moves do not reach the
// maximum velocity. Independent of the controller: usable alone (C functions mlc_motion_* in maglevctl.h).
// Units: mm and deg, per s, s^2, s^3. move_to plans (bisection, ~100 steps); step is real-time.
#pragma once

#include <string>

namespace mlc {

class MotionProfile {
public:
    // Limits, 6 values each (x, y, z, roll, pitch, yaw), > 0. False with a message if not.
    bool configure(const double* max_velocity, const double* max_acceleration, const double* max_jerk,
                   std::string& err);
    void reset(const double* pose);          // at rest at pose
    bool move_to(const double* target);      // false while a move runs (the move goes on)
    bool step(double dt);                    // advances the time; true while moving
    bool moving() const { return moving_; }
    const double* pose() const { return pose_; }
    const double* velocity() const { return vel_; }
    const double* acceleration() const { return acc_; }

private:
    void evaluate();

    double v_[6] = {}, a_[6] = {}, j_[6] = {};
    double start_[6] = {}, delta_[6] = {};
    double pose_[6] = {}, vel_[6] = {}, acc_[6] = {};
    double seg_t_[7] = {}, seg_j_[7] = {};   // path parameter s (0..1): duration and jerk of each phase
    double t_ = 0.0, duration_ = 0.0;
    bool moving_ = false;
};

}  // namespace mlc
