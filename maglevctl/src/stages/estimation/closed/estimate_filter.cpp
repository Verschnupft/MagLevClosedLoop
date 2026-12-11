#include "stages/estimation/closed/estimate_filter.hpp"

#include "support/util/so3.hpp"

namespace mlc {

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

static const float MAX_SPEED = 1.0f;    // m/s: finite differences above this are clipped (outlier guard)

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

}  // namespace mlc
