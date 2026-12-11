// [sequence] name = lift_off: the template's sequence once the drives are enabled: rest (500 cycles) and settle (4000
// cycles) at zero current while the reference follows the centre of the tile below the mover; then lift-off at 1 um
// per cycle to 4 mm over that tile centre, level, yaw 0. The wrench ramps up over control cycles 100..200.
#pragma once

#include "core/stages.hpp"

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

// [sequence] name = external: the reference comes from the host (mlc_set_reference, e.g. from the trajectory planner
// in trajectory/). Rest and settle as lift_off (the reference follows the estimate); then the controller holds the
// estimated pose until the host sets a reference, with the soft start of lift_off. A reference without pose switches
// the controller off (the mover has landed) until the drives are enabled again.
class ExternalSequence : public Sequence {
public:
    bool configure(const Config&, const Grid&, std::string&) override { return true; }
    void reset(float x_mm, float y_mm) override;
    bool step(const float* pos, float& wrench_scale) override;
    const float* setpos() const override { return setpos_; }
    const float* setvel() const override { return setvel_; }
    const float* setacc() const override { return setacc_; }
    bool set_reference(const float* pose, const float* vel, const float* acc) override;

private:
    unsigned long long counter_ = 0;
    bool off_ = false;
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
