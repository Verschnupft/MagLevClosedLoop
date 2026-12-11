// The wrench -> coil current step (Actuation "halbach_dq"), in src/wrench_to_currents.cpp. Input WtcInput: stages.hpp.
#pragma once

#include "core/stages.hpp"   // WtcInput

namespace mlc {

// Write uv for every tile, 48 values per tile, tile after tile: uv[48 t + i] = u_i, uv[48 t + 24 + i] = v_i, the
// alpha / beta current of coil unit i of tile t, 1 = 19000 increments (= 33 A). Units far from the mover: 0.
// Return false -> zero current in this cycle. The slew limit, coil cap and power limit (per tile) are applied after.
// Called every control cycle: no allocation, no file I/O, no locks, bounded loops.
bool wrench_to_currents(const WtcInput& in, float* uv);

// [actuation] name = halbach_dq: wrench_to_currents.
class HalbachDqActuation : public Actuation {
public:
    bool configure(const Config&, const Grid&, std::string&) override { return true; }
    bool compute(const WtcInput& in, float* uv) override { return wrench_to_currents(in, uv); }
};

}  // namespace mlc
