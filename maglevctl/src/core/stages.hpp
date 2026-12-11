// The exchangeable stages of one cycle. maglevctl.cpp runs them between its fixed steps (overheat check, CoE state
// machine before; slew limit, coil cap, power limit after):
//   Compensation -> PoseEstimation -> Sequence -> Controller (+ Feedforward) -> Actuation
// Implementations live in src/stages/<stage>/. PoseEstimation is either closed (estimation/closed, e.g. the
// template's own fit) or modular: a SensorSelection, PoseEstimator and PoseFilter (estimation/modular). factory.cpp
// builds the implementations named in the config ([<stage>] name = ...).
// configure() is not real-time and returns false with a message in err; every other method runs once per cycle
// (no allocation, no file I/O, no locks).
#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "core/apm4330.h"
#include "core/config.hpp"

namespace mlc {

class Network;

const float DT = 0.00025f;   // s, 4 kHz
const float TILE_MM = 240.f;
const int HALL_PER_TILE = 150;   // 50 triaxial Hall sensors
const int COILS_PER_TILE = 24;   // three-phase coil units; uv and alphabeta: 2 values each

typedef std::array<double, 6> Vec6;   // pose: x, y, z (mm, info frame), roll, pitch, yaw (deg, R = Rz Ry Rx)

// The tile array; tile t = row * cols + col, row 0 = top. Array frame: m, array centre = 0. Info frame: mm,
// bottom-left corner of the array = 0.
struct Grid {
    int rows = 1, cols = 1;
    int tiles() const { return rows * cols; }
    float x_mm(float x) const { return x * 1000.f + 0.5f * TILE_MM * (float)cols; }
    float y_mm(float y) const { return y * 1000.f + 0.5f * TILE_MM * (float)rows; }
    float x_m(float x) const { return (x - 0.5f * TILE_MM * (float)cols) * 0.001f; }
    float y_m(float y) const { return (y - 0.5f * TILE_MM * (float)rows) * 0.001f; }
};

// Pose and velocities for the controller, array frame.
struct Estimate {
    float p[3] = {};                            // bottom-face centre, m
    float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};  // mover -> world; the quarter turn nearest the previous cycle's
    float vel[3] = {};                          // m/s
    float omega[3] = {};                        // rad/s, world frame
};

// Reference pose; velocity (for the controller) and acceleration (for the feed-forward), world frame, zero if the
// sequence has none.
struct Reference {
    float p[3] = {};                            // m, bottom-face centre
    float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float vel[3] = {}, acc[3] = {};             // m/s, m/s^2
    float omega[3] = {}, alpha[3] = {};         // rad/s, rad/s^2
};

// Raw Hall values -> Hall values of the mover alone: subtracts the field of the coils at the sensors.
class Compensation {
public:
    virtual ~Compensation() {}
    virtual bool configure(const Config& c, const Grid& g, std::string& err) = 0;
    // hall_raw: 150 increments per tile; d, q, phi: the command applied now, 24 per tile; hall: 150 per tile.
    virtual void compensate(const int16_t* hall_raw, const int16_t* d, const int16_t* q, const uint16_t* phi,
                            float* hall) = 0;
};

// Pose and velocity for the controller, every cycle.
class PoseEstimation {
public:
    virtual ~PoseEstimation() {}
    virtual bool configure(const Config& c, const Grid& g, std::string& err) = 0;
    // hall: compensated, 150 per tile. wrench: the wrench acting on the mover since the last cycle (world frame, N and
    // N m about the CoM), nullptr if none. False on a device / network error (err).
    virtual bool update(const float* hall, const double* wrench, Estimate& est, std::string& err) = 0;
    // The drives were switched off: the sequence starts again.
    virtual void drives_off() {}
    // Last good position (m, array frame, x and y): after a restart the sequence hovers over its tile.
    virtual const float* hold_position() const = 0;
    // The pose network, for mlc_network_infer; nullptr if there is none.
    virtual Network* network() = 0;
};

// Which sensors a pose estimator uses, for a mover near a position.
class SensorSelection {
public:
    virtual ~SensorSelection() {}
    virtual bool configure(const Config& c, const Grid& g, std::string& err) = 0;
    virtual const char* name() const = 0;   // the config name ([sensors] name)
    virtual int count() const = 0;          // sensors per selection
    // Sensors for a mover near (x_mm, y_mm), info frame: index = tile * 50 + sensor, count() of them, in the order the
    // estimator expects. offset_mm: the estimator's x, y are relative to offset + (120, 120) mm.
    virtual void select(double x_mm, double y_mm, int* index, double* offset_mm) = 0;
};

// One frame -> one pose (no memory of earlier frames besides what it needs internally).
class PoseEstimator {
public:
    virtual ~PoseEstimator() {}
    virtual bool configure(const Config& c, const Grid& g, std::string& err) = 0;
    // Pose of this frame from the sensors around prior (x, y); have = false: no estimate in this frame. False on a
    // device / network error (err).
    virtual bool estimate(const float* hall, const Vec6& prior, Vec6& pose, bool& have, std::string& err) = 0;
    virtual Network* network() { return nullptr; }
};

// Pose estimates -> filtered pose and velocity. Every estimate moves to the 90-degree yaw branch of the filter state.
class PoseFilter {
public:
    virtual ~PoseFilter() {}
    virtual bool configure(const Config& c, const MoverParams& mp, std::string& err) = 0;
    virtual void reset(const Vec6& pose) = 0;
    // Pose of this cycle before the estimate. wrench as in PoseEstimation::update.
    virtual Vec6 predict(const double* wrench) = 0;
    // pose: the estimate, nullptr if there is none. rate in mm/s and deg/s (Euler angle rates).
    virtual void update(const Vec6* pose, Vec6& pose_out, Vec6& rate_out) = 0;
};

// The reference: what the mover should do once the drives are enabled.
class Sequence {
public:
    virtual ~Sequence() {}
    virtual bool configure(const Config& c, const Grid& g, std::string& err) = 0;
    // Start again (drives off); x_mm, y_mm: last good position, info frame.
    virtual void reset(float x_mm, float y_mm) = 0;
    // One cycle with the drives enabled; pos: estimated pose, info frame (mm, deg). Returns true while the controller
    // runs; wrench_scale (0..1) then scales its wrench (soft start).
    virtual bool step(const float* pos, float& wrench_scale) = 0;
    // Reference pose, info frame (mm, deg).
    virtual const float* setpos() const = 0;
    // Its velocity and acceleration (mm/s, deg/s Euler rates; per s^2); nullptr: none.
    virtual const float* setvel() const { return nullptr; }
    virtual const float* setacc() const { return nullptr; }
    // Reference from the host (mlc_set_reference); false if the sequence takes none.
    virtual bool set_reference(const float* pose, const float* vel, const float* acc) { return false; }
};

// Estimate + reference -> desired wrench (world frame: Fx Fy Fz in N with gravity, Tx Ty Tz in N m about the CoM).
class Controller {
public:
    virtual ~Controller() {}
    virtual bool configure(const Config& c, const MoverParams& mp, std::string& err) = 0;
    virtual void reset() = 0;
    virtual void step(const Estimate& e, const Reference& r, float* wrench) = 0;
};

// Reference -> wrench added to the controller's (same frame and units).
class Feedforward {
public:
    virtual ~Feedforward() {}
    virtual bool configure(const Config& c, const MoverParams& mp, std::string& err) = 0;
    virtual void step(const Estimate& e, const Reference& r, float* wrench) = 0;
};

// Input of Actuation.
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

// Wrench -> alpha / beta current of every coil unit: uv[48 t + i] = u_i, uv[48 t + 24 + i] = v_i of coil unit i of
// tile t, 1 = 19000 increments (= 33 A); units far from the mover: 0. False -> zero current in this cycle. The slew
// limit, coil cap and power limit (per tile) are applied after.
class Actuation {
public:
    virtual ~Actuation() {}
    virtual bool configure(const Config& c, const Grid& g, std::string& err) = 0;
    virtual bool compute(const WtcInput& in, float* uv) = 0;
};

}  // namespace mlc
