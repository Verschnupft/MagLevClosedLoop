// [compensation] name = stator_cascade: the template's identified model of the coils' field at the Hall sensors
// (third_party/nc/stator_cascade.h, FIR cascade). Per tile: its own coils -> its own sensors.
#pragma once

#include <vector>

#include "core/stages.hpp"

#include "third_party/nc/stator_cascade.h"

namespace mlc {

class StatorCascadeCompensation : public Compensation {
public:
    bool configure(const Config& c, const Grid& g, std::string& err) override;
    void compensate(const int16_t* hall_raw, const int16_t* d, const int16_t* q, const uint16_t* phi,
                    float* hall) override;

private:
    StatorCascadeModel scm_{};
    std::vector<StatorCascadeState> scs_;   // one per tile
    std::vector<int> idle_;                 // cycles since the tile's last non-zero command
    std::vector<float> pred_;               // 150
};

}  // namespace mlc
