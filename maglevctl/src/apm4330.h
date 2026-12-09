// The mover: Beckhoff APM4330 (155 x 155 x 12 mm, 20 magnets; looks the same after a 90 deg turn).
// Magnet model for the Gauss-Newton pose fit: third_party/nc/mover_field_apm4330.h. Default PID gains: [control] in
// configs/apm4330.ini (per unit mass / inertia, i.e. accelerations).
#pragma once
#include "../third_party/nc/mover_field_apm4330.h"   // MOVER_MAGNETS, Hall element geometry

namespace mlc {

struct MoverParams {
    float mass = 1.237f;                                 // kg
    float inertia[3] = {0.001932f, 0.001932f, 0.003839f};   // principal moments about the CoM, body axes (kg m^2)
    float com_z = 0.005599f;                             // CoM above the bottom-face centre, body z (m)
};

}  // namespace mlc
