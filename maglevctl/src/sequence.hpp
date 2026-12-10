// [sequence] name = lift_off: the template's sequence once the drives are enabled: rest (500 cycles) and settle (4000
// cycles) at zero current while the reference follows the centre of the tile below the mover; then lift-off at 1 um
// per cycle to 4 mm over that tile centre, level, yaw 0. The wrench ramps up over control cycles 100..200.
#pragma once

#include <array>
#include <vector>

#include "motion_profile.hpp"
#include "stages.hpp"

namespace mlc {

class LiftOffSequence : public Sequence {
public:
    bool configure(const Config& c, const Grid& g, std::string& err) override;
    void reset(float x_mm, float y_mm) override;
    bool step(const float* pos, float& wrench_scale) override;
    const float* setpos() const override { return setpos_; }

private:
    void tile_centre_mm(float x, float y, float* cx, float* cy) const;

    Grid g_;
    unsigned long long counter_ = 0;   // cycles since the drives were enabled
    float setpos_[6] = {};
};

// [sequence] name = program: rest and settle as lift_off (the reference follows the estimate), then from the estimated
// pose the targets of the file [sequence] program, one MotionProfile move each ([motion] max_velocity,
// max_acceleration, max_jerk: 6 values each, mm and deg per s, s^2, s^3; default: Beckhoff TF5430 default dynamics,
// yaw 90 / 180 / 900). File: one target per line, "x y z roll pitch yaw hold_s", x and y relative to the centre of
// the tile the mover rests on (mm), z (mm) and angles (deg) absolute, hold_s: wait after the move; '#' comments.
// The moves start once the wrench has ramped up (control cycle 200). After the last target the controller holds it;
// a last target with z <= 0 lands: the controller switches off.
class ProgramSequence : public Sequence {
public:
    bool configure(const Config& c, const Grid& g, std::string& err) override;
    void reset(float x_mm, float y_mm) override;
    bool step(const float* pos, float& wrench_scale) override;
    const float* setpos() const override { return setpos_; }
    const float* setvel() const override { return setvel_; }
    const float* setacc() const override { return setacc_; }
    bool done() const override { return done_; }

private:
    Grid g_;
    MotionProfile motion_;
    std::vector<std::array<double, 7>> targets_;
    size_t next_ = 0;
    double hold_s_ = 0.0, centre_[2] = {};
    unsigned long long counter_ = 0;
    bool done_ = false;
    float setpos_[6] = {}, setvel_[6] = {}, setacc_[6] = {};
};

// [sequence] name = passive: never controls (zero current, drives enabled): the mover can be moved by hand while the
// pose is estimated every cycle. The reference shows the estimate.
class PassiveSequence : public Sequence {
public:
    bool configure(const Config&, const Grid&, std::string&) override { return true; }
    void reset(float, float) override { for (int i = 0; i < 6; ++i) setpos_[i] = 0.f; }
    bool step(const float* pos, float& wrench_scale) override
    {
        for (int i = 0; i < 6; ++i) setpos_[i] = pos[i];
        wrench_scale = 0.f;
        return false;
    }
    const float* setpos() const override { return setpos_; }

private:
    float setpos_[6] = {};
};

}  // namespace mlc
