// [compensation] name = none: the raw Hall values unchanged (simulation without the coil field in the Hall data).
#pragma once

#include "core/stages.hpp"

namespace mlc {

class NoCompensation : public Compensation {
public:
    bool configure(const Config&, const Grid& g, std::string&) override { n_ = HALL_PER_TILE * g.tiles(); return true; }
    void compensate(const int16_t* hall_raw, const int16_t*, const int16_t*, const uint16_t*, float* hall) override
    {
        for (int i = 0; i < n_; ++i) hall[i] = (float)hall_raw[i];
    }

private:
    int n_ = 0;
};

}  // namespace mlc
