#include "sequence.hpp"

#include <cmath>

namespace mlc {

static const unsigned REST_CYCLES = 500;      // zero current
static const unsigned SETTLE_CYCLES = 4000;   // zero current, filters settle
static const float LIFT_RATE_MM = 0.001f;     // lift-off speed, mm per cycle
static const float HOVER_Z_MM = 4.f;          // hover over the centre of the tile the mover rests on, level, yaw 0

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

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
    // soft start: the wrench ramps up over control cycles 100..200
    const float k = (float)(long long)(counter_ - REST_CYCLES - SETTLE_CYCLES - 100);
    wrench_scale = control ? clampf(k / 100.0f, 0.000001f, 1.0f) : 0.f;
    return control;
}

}  // namespace mlc
