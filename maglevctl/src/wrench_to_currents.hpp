// The wrench -> coil current step: YOURS, in src/wrench_to_currents.cpp.
#pragma once

namespace mlc {

struct WtcInput {
    float wrench[6];   // desired wrench, world frame: Fx Fy Fz (N, gravity included), Tx Ty Tz (N m, about the CoM)
    float p[3];        // bottom-face centre, m, centre of the tile array = 0
    float com[3];      // centre of mass, m
    float R[9];        // attitude, mover -> world, row-major
    float vel[3];      // m/s
    float omega[3];    // rad/s, world frame
    int rows, cols;    // tile array (config [tiles]); tile t = row * cols + col, row 0 = top (largest y), col 0 = left.
                       // Centre of tile (row, col), m: x = (col + 0.5 - cols / 2) * 0.24, y = (rows / 2 - row - 0.5) * 0.24
};

// Write uv for every tile, 48 values per tile, tile after tile: uv[48 t + i] = u_i, uv[48 t + 24 + i] = v_i, the
// alpha / beta current of coil unit i of tile t, 1 = 19000 increments (= 33 A). Units far from the mover: 0.
// Return false -> zero current in this cycle. The slew limit, coil cap and power limit (per tile) are applied after.
// Called every control cycle: no allocation, no file I/O, no locks, bounded loops.
bool wrench_to_currents(const WtcInput& in, float* uv);

}  // namespace mlc
