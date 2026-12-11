// The program of targets (see include/maglevtraj.h): one MotionProfile move per target, then its hold time.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "config.hpp"
#include "motion_profile.hpp"

namespace mlt {

class Program {
public:
    enum State { AT_REST = 0, MOVING = 1, LANDED = 2 };

    bool configure(const Config& c, std::string& err);   // not real-time
    void start(const double* pose);
    State step(double dt);
    bool move_to(const double* target);   // false while a move or the program runs
    bool started() const { return started_; }
    const MotionProfile& motion() const { return motion_; }

private:
    MotionProfile motion_;
    std::vector<std::array<double, 7>> targets_;
    size_t next_ = 0;
    double hold_s_ = 0.0, centre_[2] = {}, rest_z_mm_ = 0.0;
    bool started_ = false;
};

}  // namespace mlt
