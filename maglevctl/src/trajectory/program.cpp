#include "program.hpp"

#include <cmath>
#include <fstream>
#include <sstream>

namespace mlt {

static const double TILE_MM = 240.0;
// Beckhoff TF5430 default dynamics (x, y, z, roll, pitch); yaw: the simulation's values
static const double DEFAULT_VELOCITY[6] = {100, 100, 5, 5, 5, 90};   // mm/s, deg/s
static const double DEFAULT_ACCELERATION[6] = {200, 200, 20, 20, 20, 180};
static const double DEFAULT_JERK[6] = {1000, 1000, 100, 100, 100, 900};

bool Program::configure(const Config& c, std::string& err)
{
    double v[6], a[6], j[6];
    for (int i = 0; i < 6; ++i) { v[i] = DEFAULT_VELOCITY[i]; a[i] = DEFAULT_ACCELERATION[i]; j[i] = DEFAULT_JERK[i]; }
    const char* keys[3] = {"motion.max_velocity", "motion.max_acceleration", "motion.max_jerk"};
    double* out[3] = {v, a, j};
    for (int k = 0; k < 3; ++k)
        if (!c.str(keys[k], "").empty() && !c.numbers(keys[k], out[k], 6)) { err = std::string(keys[k]) + ": 6 values"; return false; }
    if (!motion_.configure(v, a, j, err)) return false;
    const std::string file = c.path("program.file");
    if (file.empty()) return true;
    std::ifstream f(file);
    if (!f) { err = "program.file: cannot read '" + file + "'"; return false; }
    std::string line;
    for (int n = 1; std::getline(f, line); ++n) {
        line = line.substr(0, line.find('#'));
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        std::istringstream s(line);
        std::array<double, 7> t{};
        for (double& x : t) s >> x;
        if (!s) { err = file + ":" + std::to_string(n) + ": not \"x y z roll pitch yaw hold_s\""; return false; }
        targets_.push_back(t);
    }
    if (targets_.empty()) { err = file + ": no targets"; return false; }
    return true;
}

void Program::start(const double* pose)
{
    motion_.reset(pose);
    centre_[0] = (std::floor(pose[0] / TILE_MM) + 0.5) * TILE_MM;
    centre_[1] = (std::floor(pose[1] / TILE_MM) + 0.5) * TILE_MM;
    rest_z_mm_ = pose[2];
    next_ = 0;
    hold_s_ = 0.0;
    started_ = true;
}

Program::State Program::step(double dt)
{
    if (motion_.moving()) motion_.step(dt);
    else if (hold_s_ > 0.0) hold_s_ -= dt;
    else if (next_ < targets_.size()) {
        const std::array<double, 7>& t = targets_[next_++];
        const double target[6] = {centre_[0] + t[0], centre_[1] + t[1], t[2] <= 0.0 ? rest_z_mm_ : t[2], t[3], t[4], t[5]};
        motion_.move_to(target);
        hold_s_ = t[6];
        motion_.step(dt);
    }
    if (motion_.moving() || hold_s_ > 0.0 || next_ < targets_.size()) return MOVING;
    return !targets_.empty() && targets_.back()[2] <= 0.0 ? LANDED : AT_REST;
}

bool Program::move_to(const double* target)
{
    if (!started_ || motion_.moving() || hold_s_ > 0.0 || next_ < targets_.size()) return false;
    return motion_.move_to(target);
}

}  // namespace mlt
