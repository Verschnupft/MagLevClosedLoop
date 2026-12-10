#include "sequence.hpp"

#include <cmath>
#include <fstream>
#include <sstream>

namespace mlc {

static const unsigned REST_CYCLES = 500;      // zero current
static const unsigned SETTLE_CYCLES = 4000;   // zero current, filters settle
static const float LIFT_RATE_MM = 0.001f;     // lift-off speed, mm per cycle
static const float HOVER_Z_MM = 4.f;          // hover over the centre of the tile the mover rests on, level, yaw 0

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

// soft start: the wrench ramps up over control cycles 100..200
static float ramp(unsigned long long counter)
{
    const float k = (float)(long long)(counter - REST_CYCLES - SETTLE_CYCLES - 100);
    return clampf(k / 100.0f, 0.000001f, 1.0f);
}

bool LiftOffSequence::configure(const Config&, const Grid& g, std::string&)
{
    g_ = g;
    return true;
}

// centre (mm, info frame) of the tile below (x, y) (mm, info frame)
void LiftOffSequence::tile_centre_mm(float x, float y, float* cx, float* cy) const
{
    const float col = std::floor(clampf(x / TILE_MM, 0.f, (float)g_.cols - 0.5f));
    const float row_from_bottom = std::floor(clampf(y / TILE_MM, 0.f, (float)g_.rows - 0.5f));
    *cx = (col + 0.5f) * TILE_MM;
    *cy = (row_from_bottom + 0.5f) * TILE_MM;
}

void LiftOffSequence::reset(float x_mm, float y_mm)
{
    counter_ = 0;
    for (int i = 0; i < 6; ++i) setpos_[i] = 0.f;
    tile_centre_mm(x_mm, y_mm, &setpos_[0], &setpos_[1]);
}

bool LiftOffSequence::step(const float* pos, float& wrench_scale)
{
    ++counter_;
    const bool control = counter_ > REST_CYCLES + SETTLE_CYCLES;
    if (control) setpos_[2] = std::fmin(setpos_[2] + LIFT_RATE_MM, HOVER_Z_MM);
    else tile_centre_mm(pos[0], pos[1], &setpos_[0], &setpos_[1]);
    wrench_scale = control ? ramp(counter_) : 0.f;
    return control;
}

// Beckhoff TF5430 default dynamics (x, y, z, roll, pitch); yaw: the simulation's value (yaw stays 0 here)
static const double DEFAULT_VELOCITY[6] = {100, 100, 5, 5, 5, 90};        // mm/s, deg/s
static const double DEFAULT_ACCELERATION[6] = {200, 200, 20, 20, 20, 180};
static const double DEFAULT_JERK[6] = {1000, 1000, 100, 100, 100, 900};

bool ProgramSequence::configure(const Config& c, const Grid& g, std::string& err)
{
    g_ = g;
    double v[6], a[6], j[6];
    for (int i = 0; i < 6; ++i) { v[i] = DEFAULT_VELOCITY[i]; a[i] = DEFAULT_ACCELERATION[i]; j[i] = DEFAULT_JERK[i]; }
    const char* keys[3] = {"motion.max_velocity", "motion.max_acceleration", "motion.max_jerk"};
    double* out[3] = {v, a, j};
    for (int k = 0; k < 3; ++k)
        if (!c.str(keys[k], "").empty() && !c.numbers(keys[k], out[k], 6)) { err = std::string(keys[k]) + ": 6 values"; return false; }
    if (!motion_.configure(v, a, j, err)) return false;
    const std::string file = c.path("sequence.program");
    std::ifstream f(file);
    if (file.empty() || !f) { err = "sequence.program: cannot read '" + file + "'"; return false; }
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

void ProgramSequence::reset(float, float)
{
    counter_ = 0;
    next_ = 0;
    hold_s_ = 0.0;
    done_ = false;
    for (int i = 0; i < 6; ++i) setpos_[i] = setvel_[i] = setacc_[i] = 0.f;
}

bool ProgramSequence::step(const float* pos, float& wrench_scale)
{
    ++counter_;
    if (counter_ <= REST_CYCLES + SETTLE_CYCLES) {   // rest, settle: the reference follows the estimate
        for (int i = 0; i < 6; ++i) setpos_[i] = pos[i];
        wrench_scale = 0.f;
        return false;
    }
    if (counter_ == REST_CYCLES + SETTLE_CYCLES + 1) {   // control starts at the estimated pose
        double start[6];
        for (int i = 0; i < 6; ++i) start[i] = pos[i];
        motion_.reset(start);
        const float col = std::floor(clampf(pos[0] / TILE_MM, 0.f, (float)g_.cols - 0.5f));
        const float row = std::floor(clampf(pos[1] / TILE_MM, 0.f, (float)g_.rows - 0.5f));
        centre_[0] = (col + 0.5f) * TILE_MM;
        centre_[1] = (row + 0.5f) * TILE_MM;
    }
    wrench_scale = ramp(counter_);
    if (counter_ >= REST_CYCLES + SETTLE_CYCLES + 200) {
        if (motion_.moving()) motion_.step(DT);
        else if (hold_s_ > 0.0) hold_s_ -= DT;
        else if (next_ < targets_.size()) {
            const std::array<double, 7>& t = targets_[next_++];
            const double target[6] = {centre_[0] + t[0], centre_[1] + t[1], t[2], t[3], t[4], t[5]};
            motion_.move_to(target);
            hold_s_ = t[6];
            motion_.step(DT);
        }
        else done_ = true;
    }
    for (int i = 0; i < 6; ++i) {
        setpos_[i] = (float)motion_.pose()[i];
        setvel_[i] = (float)motion_.velocity()[i];
        setacc_[i] = (float)motion_.acceleration()[i];
    }
    const bool landed = done_ && targets_.back()[2] <= 0.0;
    if (landed) wrench_scale = 0.f;
    return !landed;
}

}  // namespace mlc
