#include "stator_compensation.hpp"

#include <algorithm>
#include <cmath>

#include "../third_party/nc/stator_model_cascade.h"

namespace mlc {

static const float TWO_PI = 6.28318530717958647692f;

bool StatorCascadeCompensation::configure(const Config&, const Grid& g, std::string&)
{
    scm_ = StatorCascadeModel{SC_H, SC_W, SC_DELAY, SC_NDELAY, SC_RANK, SC_E, SC_K};
    scs_.resize(g.tiles());
    for (auto& s : scs_) scs_reset(&s);
    idle_.assign(g.tiles(), 0);
    pred_.resize(150);
    return true;
}

// The command applied now enters the model; its prediction is subtracted from the raw values.
void StatorCascadeCompensation::compensate(const int16_t* hall_raw, const int16_t* d, const int16_t* q,
                                           const uint16_t* phi, float* hall)
{
    float* pred = pred_.data();
    for (int t = 0; t < (int)scs_.size(); ++t) {
        float cph[24], sph[24];
        for (int u = 0; u < 24; ++u) {
            const float a = (float)phi[24 * t + u] * (TWO_PI / 65535.0f);
            cph[u] = std::cos(a); sph[u] = std::sin(a);
        }
        scs_push(&scs_[t], d + 24 * t, q + 24 * t, cph, sph);
        bool zero = true;
        for (int u = 0; u < 24; ++u) zero = zero && d[24 * t + u] == 0 && (q[24 * t + u] & ~1) == 0;
        idle_[t] = zero ? idle_[t] + (idle_[t] < 2 * SCS_TAPS) : 0;
        if (idle_[t] >= 2 * SCS_TAPS)   // the model is FIR: zero commands for 2 x its length -> exactly 0
            std::fill(pred, pred + 150, 0.f);
        else
            scs_predict(&scs_[t], &scm_, pred);
        for (int i = 0; i < 150; ++i) hall[150 * t + i] = (float)hall_raw[150 * t + i] - pred[i];
    }
}

}  // namespace mlc
