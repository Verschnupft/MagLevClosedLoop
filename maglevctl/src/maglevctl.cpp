// maglevctl: one TwinCAT cycle (mlc_cycle) for the APM4330 on a rows x cols tile array (config [tiles]).
//   overheat check -> CoE state machine -> stator-field compensation -> pose -> filters -> sequence -> PID -> wrench
//   -> wrench_to_currents -> d / q / phi (slew limit, coil cap, power limit) -> alphabeta, info area.
#include "../include/maglevctl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "apm4330.h"
#include "config.hpp"
#include "controller.hpp"
#include "gauss_newton.hpp"
#include "gn_math.hpp"
#include "network.hpp"
#include "so3.hpp"
#include "wrench_to_currents.hpp"

#include "../third_party/nc/stator_cascade.h"
#include "../third_party/nc/stator_model_cascade.h"

using namespace mlc;

namespace {

const float DT = 0.00025f;                // 4 kHz

// sequence after the drives are enabled
const unsigned REST_CYCLES = 500;         // zero current
const unsigned SETTLE_CYCLES = 4000;      // zero current, filters settle
const float LIFT_RATE_MM = 0.001f;        // lift-off speed, mm per cycle
const float HOVER_Z_MM = 4.f;             // hover over the centre of the tile the mover rests on, level, yaw 0
const float TILE_MM = 240.f;

// pose
const unsigned START_PERIOD = 4;          // without a track, a (re)start of the pose fit every 4th cycle

// drive command
const float UNIT_INCR = 19000.f;          // increments per unit of uv
const float COIL_LIMIT = 19000.f;         // per-coil current cap, increments
const float SLEW_LIMIT = 4000.f;          // max change of a coil's current phasor per cycle, increments
const float POWER_CONTINUOUS_W = 140.f;   // power limit per tile = (PSU time to shutdown - 600 ms) * 0.4 W/ms + 140 W,
const float POWER_MAX_W = 240.f;          //   at most 240 W, at least 0
const float R_COIL = 0.064f;              // ohm per coil (incl. drive electronics), for the power estimate
const float INCR_PER_A = 575.44f;

// drive safety
const int OVERHEAT_TEMP = 600;            // any drive of any tile above -> zero current, drives off ...
const int OVERHEAT_CLEAR_TEMP = 500;      // ... until all are below
const unsigned long long COE_WAIT = 2000; // cycles between CoE controlword steps
const int STATUS_ENABLED = 4135;          // CoE status word "operation enabled"

const float TWO_PI = 6.28318530717958647692f;

float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

uint16_t angle_u16(float a)
{
    if (a < 0.0f) a += TWO_PI;
    return (uint16_t)(((int)(a / TWO_PI * 65535.0f + 0.5f)) & 0xffff);
}

}  // namespace

struct MlcHandle {
    std::string err;
    int rows = 1, cols = 1, n_tiles = 1;
    MoverParams mp;
    ControlParams cp;

    // stator-field compensation
    StatorCascadeModel scm{SC_H, SC_W, SC_DELAY, SC_NDELAY, SC_RANK, SC_E, SC_K};
    std::vector<StatorCascadeState> scs;   // one per tile (each tile's coils -> its own sensors)
    std::vector<int> scs_idle;             // cycles since the tile's last non-zero command

    // pose
    GaussNewton gn;
    Network net;
    bool have_net = false;
    float net_out[8] = {};
    bool have_pose = false;
    float last_p[3] = {}, last_R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};   // last accepted pose (m, array centre = 0)
    unsigned start_wait = 0;

    // filters, controller, sequence
    EstimateFilter efilt;
    Estimate est;
    Controller ctl;
    unsigned long long counter = 0;   // cycles since the drives were enabled
    float setpos[6] = {};

    // module
    unsigned long long m_counter = 0;
    bool overheat = false;

    // buffers, sized in mlc_create
    std::vector<float> hall, pred, uv;
    std::vector<float> prev_ab;       // last sent current phasors per tile (alpha 0..23, beta 0..23), for the slew limit
};

// array frame (m, array centre = 0) <-> info frame (mm, bottom-left corner of the array = 0)
static float x_mm(const MlcHandle* h, float x) { return x * 1000.f + 0.5f * TILE_MM * (float)h->cols; }
static float y_mm(const MlcHandle* h, float y) { return y * 1000.f + 0.5f * TILE_MM * (float)h->rows; }
static float x_m(const MlcHandle* h, float x) { return (x - 0.5f * TILE_MM * (float)h->cols) * 0.001f; }
static float y_m(const MlcHandle* h, float y) { return (y - 0.5f * TILE_MM * (float)h->rows) * 0.001f; }

// centre (mm, info frame) of the tile below (x, y) (mm, info frame)
static void tile_centre_mm(const MlcHandle* h, float x, float y, float* cx, float* cy)
{
    const float col = std::floor(clampf(x / TILE_MM, 0.f, (float)h->cols - 0.5f));
    const float row_from_bottom = std::floor(clampf(y / TILE_MM, 0.f, (float)h->rows - 0.5f));
    *cx = (col + 0.5f) * TILE_MM;
    *cy = (row_from_bottom + 0.5f) * TILE_MM;
}

// ── per-cycle parts ──────────────────────────────────────────────────────────────────────────────────────────────────
static void reset_sequence(MlcHandle* h)
{
    h->counter = 0;
    h->efilt.reset();
    h->ctl.reset();
    for (int i = 0; i < 6; ++i) h->setpos[i] = 0.f;
    tile_centre_mm(h, x_mm(h, h->last_p[0]), y_mm(h, h->last_p[1]), &h->setpos[0], &h->setpos[1]);
}

static void zero_current(MlcHandle* h, MlcTcOutput* o, int16_t q)
{
    for (int i = 0; i < 24 * h->n_tiles; ++i) {
        o->d[i] = 0; o->q[i] = q; o->phi[i] = 0;
        o->alphabeta[2 * i] = 0; o->alphabeta[2 * i + 1] = q;   // phi = 0: alpha = d, beta = q
    }
    std::fill(h->prev_ab.begin(), h->prev_ab.end(), 0.f);
}

// pose of this cycle from stator-compensated Hall (p in m, array centre = 0); false on a network error
static bool estimate(MlcHandle* h, const float* hall, float* p, float* R)
{
    float p0[3] = {0.f, 0.f, 0.f}, R0[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (!h->gn.tracking()) {
        // a start costs ~4 fit iterations (+ the network): at most every START_PERIOD cycles, the pose is held between
        if (h->start_wait > 0) {
            --h->start_wait;
            std::memcpy(p, h->last_p, sizeof h->last_p);
            std::memcpy(R, h->last_R, sizeof h->last_R);
            return true;
        }
        h->start_wait = START_PERIOD - 1;
        // the tile with the strongest field: the mover is above it
        int tile = 0;
        float best = -1.f;
        for (int t = 0; t < h->n_tiles; ++t) {
            float e = 0.f;
            for (int i = 0; i < 150; ++i) e += hall[150 * t + i] * hall[150 * t + i];
            if (e > best) { best = e; tile = t; }
        }
        const float cx = ((float)(tile % h->cols) + 0.5f - 0.5f * (float)h->cols) * 0.24f;
        const float cy = (0.5f * (float)h->rows - (float)(tile / h->cols) - 0.5f) * 0.24f;
        if (h->have_net) {   // start from the network's pose (the network sees that tile, tile-centred)
            if (!h->net.infer(hall + 150 * tile, h->net_out)) { h->err = "pose network: " + h->net.last_error(); return false; }
            prm::features8_to_pose(h->net_out, p0, R0);
            p0[0] += cx; p0[1] += cy;
        } else if (h->have_pose) {   // start from the last good pose
            std::memcpy(p0, h->last_p, sizeof p0);
            std::memcpy(R0, h->last_R, sizeof R0);
        } else {             // at first: the centre of that tile, resting
            p0[0] = cx; p0[1] = cy;
        }
    }
    if (h->gn.fit(hall, p0, R0, p, R)) {   // accepted
        h->have_pose = true;
        std::memcpy(h->last_p, p, sizeof h->last_p);
        std::memcpy(h->last_R, R, sizeof h->last_R);
    }
    return true;
}

// one tile: uv (48, 1 = UNIT_INCR) -> output data area: d = |uv|, q = 1 (enable bit), phi = atan2(v, u); slew limit
// against the last sent command; coil cap; power limit; alphabeta. o and prev_ab: that tile's part.
static void drive_command(const float* uv, float psu_time_to_shutdown_ms, float* prev_ab, MlcTcOutput* o)
{
    int16_t d[24];
    uint16_t p[24];
    for (int i = 0; i < 24; ++i) {
        const float u = uv[i] * UNIT_INCR, v = uv[24 + i] * UNIT_INCR;
        const float mag = std::sqrt(u * u + v * v);
        d[i] = (int16_t)(mag < 32767.0f ? mag : 32767.0f);
        p[i] = angle_u16(mag > 1e-6f ? std::atan2(v, u) : 0.0f);
    }
    for (int i = 0; i < 24; ++i) {   // slew limit
        const float ang = (float)p[i] / 65535.0f * TWO_PI;
        float a = (float)d[i] * std::cos(ang), b = (float)d[i] * std::sin(ang);
        const float da = a - prev_ab[i], db = b - prev_ab[24 + i];
        const float step = std::sqrt(da * da + db * db);
        if (step > SLEW_LIMIT) {
            const float s = SLEW_LIMIT / step;
            a = prev_ab[i] + da * s; b = prev_ab[24 + i] + db * s;
            d[i] = (int16_t)std::sqrt(a * a + b * b);
            p[i] = angle_u16(std::atan2(b, a));
        }
    }
    for (int i = 0; i < 24; ++i)     // coil cap
        if (d[i] > COIL_LIMIT) d[i] = (int16_t)COIL_LIMIT;
    float power = 0.0f;
    for (int i = 0; i < 24; ++i) {
        const float a = d[i] / INCR_PER_A;
        power += R_COIL * a * a;
    }
    const float limit = clampf((psu_time_to_shutdown_ms - 600.0f) * 0.4f + POWER_CONTINUOUS_W, 0.0f, POWER_MAX_W);
    if (power > limit) {             // power limit: scale all currents
        const float s = std::sqrt(limit / power);
        for (int i = 0; i < 24; ++i) d[i] = (int16_t)((float)d[i] * s);
        power = limit;
    }
    for (int i = 0; i < 24; ++i) {
        o->d[i] = d[i];
        o->q[i] = 1;
        o->phi[i] = p[i];
        const float a = p[i] / 65535.0f * TWO_PI, c = std::cos(a), s = std::sin(a);
        o->alphabeta[2 * i] = (int32_t)(d[i] * c - s);       // alpha = d cos - q sin, q = 1
        o->alphabeta[2 * i + 1] = (int32_t)(d[i] * s + c);   // beta  = d sin + q cos
        prev_ab[i] = (float)d[i] * c;
        prev_ab[24 + i] = (float)d[i] * s;
    }
}

static int cycle(MlcHandle* h, const MlcTcInput* in, MlcTcOutput* out, MlcTcInfo* info)
{
    const int nt = h->n_tiles;
    ++h->m_counter;

    // 1. overheat check: zero current, drives off (q = 0) until every temperature is below the clear level
    bool cool = true;
    for (int i = 0; i < 6 * nt; ++i) {
        if (in->temps[i] > OVERHEAT_TEMP) h->overheat = true;
        if (in->temps[i] >= OVERHEAT_CLEAR_TEMP) cool = false;
    }
    if (cool && h->overheat) { h->overheat = false; h->m_counter = 0; }
    if (h->overheat) {
        h->m_counter = 0;
        reset_sequence(h);
        zero_current(h, out, 0);
        info->m_counter = h->m_counter;
        return 0;
    }

    // 2. CoE state machine: while not every tile is "operation enabled", step each tile's controlword every COE_WAIT
    //    cycles: 40 (fault) -> 131 (fault reset), 96 -> 6 (shutdown), 33 -> 7 (switch on), 35 -> 31 (enable
    //    operation), 4135 -> 31 (stays enabled)
    bool enabled = true;
    for (int t = 0; t < nt; ++t) enabled = enabled && in->statusflag[t] == STATUS_ENABLED;
    if (h->m_counter > COE_WAIT && !enabled) {
        h->m_counter = 0;
        reset_sequence(h);
        zero_current(h, out, 0);
        for (int t = 0; t < nt; ++t) {
            switch (in->statusflag[t]) {
            case 40: out->controlword[t] = 131; break;
            case 96: out->controlword[t] = 6; break;
            case 33: out->controlword[t] = 7; break;
            case 35: out->controlword[t] = 31; break;
            case STATUS_ENABLED: out->controlword[t] = 31; break;
            default: out->controlword[t] = 0; break;
            }
        }
    }

    // 3. stator-field compensation: the command applied now (`out` as it came in) enters the model of the coils'
    //    field at the Hall sensors; the prediction is subtracted. Per tile: its own coils -> its own sensors.
    float* hall = h->hall.data();
    float* pred = h->pred.data();
    for (int t = 0; t < nt; ++t) {
        float cph[24], sph[24];
        for (int u = 0; u < 24; ++u) {
            const float a = (float)out->phi[24 * t + u] * (TWO_PI / 65535.0f);
            cph[u] = std::cos(a); sph[u] = std::sin(a);
        }
        scs_push(&h->scs[t], out->d + 24 * t, out->q + 24 * t, cph, sph);
        bool zero = true;
        for (int u = 0; u < 24; ++u) zero = zero && out->d[24 * t + u] == 0 && (out->q[24 * t + u] & ~1) == 0;
        h->scs_idle[t] = zero ? h->scs_idle[t] + (h->scs_idle[t] < 2 * SCS_TAPS) : 0;
        if (h->scs_idle[t] >= 2 * SCS_TAPS)   // the model is FIR: zero commands for 2 x its length -> exactly 0
            std::fill(pred, pred + 150, 0.f);
        else
            scs_predict(&h->scs[t], &h->scm, pred);
        for (int i = 0; i < 150; ++i) hall[150 * t + i] = (float)in->hall_sens[150 * t + i] - pred[i];
    }

    // 4. pose, filters
    float p[3], R[9];
    if (!estimate(h, hall, p, R)) {
        zero_current(h, out, enabled ? 1 : 0);
        return -1;
    }
    h->efilt.update(p, R, h->est);
    info->pos[0] = x_mm(h, h->est.p[0]);
    info->pos[1] = y_mm(h, h->est.p[1]);
    info->pos[2] = h->est.p[2] * 1000.f;
    R_euler(h->est.R, &info->pos[3]);

    // 5. sequence: rest -> lift-off -> hover over the centre of the tile the mover rests on; restarts whenever the
    //    drives are not enabled
    bool control = false;
    if (!enabled) reset_sequence(h);
    else {
        ++h->counter;
        control = h->counter > REST_CYCLES + SETTLE_CYCLES;
        if (control) h->setpos[2] = std::fmin(h->setpos[2] + LIFT_RATE_MM, HOVER_Z_MM);
        else tile_centre_mm(h, info->pos[0], info->pos[1], &h->setpos[0], &h->setpos[1]);
    }
    for (int i = 0; i < 6; ++i) info->setpos[i] = h->setpos[i];

    // 6. PID -> wrench -> coil currents
    float* uv = h->uv.data();
    bool ok = false;
    if (control) {
        WtcInput w;
        Reference ref;
        ref.p[0] = x_m(h, h->setpos[0]);
        ref.p[1] = y_m(h, h->setpos[1]);
        ref.p[2] = h->setpos[2] * 0.001f;
        euler_R(&h->setpos[3], ref.R);
        h->ctl.step(h->est, ref, h->cp, w.wrench);
        // soft start: the wrench ramps up over control cycles 100..200
        const float k = (float)(long long)(h->counter - REST_CYCLES - SETTLE_CYCLES - 100);
        const float ramp = clampf(k / 100.0f, 0.000001f, 1.0f);
        for (int i = 0; i < 6; ++i) w.wrench[i] *= ramp;
        for (int i = 0; i < 3; ++i) {
            w.p[i] = h->est.p[i];
            w.com[i] = h->est.p[i] + h->est.R[3 * i + 2] * h->mp.com_z;
            w.vel[i] = h->est.vel[i];
            w.omega[i] = h->est.omega[i];
        }
        std::memcpy(w.R, h->est.R, sizeof w.R);
        w.rows = h->rows; w.cols = h->cols;
        ok = wrench_to_currents(w, uv);
        for (int i = 0; ok && i < 48 * nt; ++i) ok = std::isfinite(uv[i]);
    }
    if (ok) {
        for (int t = 0; t < nt; ++t) {
            MlcTcOutput o = {out->d + 24 * t, out->q + 24 * t, out->phi + 24 * t, out->alphabeta + 48 * t, nullptr};
            drive_command(uv + 48 * t, in->psu_input_time_to_shutdown_ms[t], h->prev_ab.data() + 48 * t, &o);
        }
    } else zero_current(h, out, enabled ? 1 : 0);
    info->m_counter = h->m_counter;
    return 0;
}

// ── C API ────────────────────────────────────────────────────────────────────────────────────────────────────────────
extern "C" {

MLC_API MlcHandle* mlc_create(const char* config_path, char* err, int err_len)
{
    std::unique_ptr<MlcHandle> h(new MlcHandle());
    std::string e;
    Config c;
    if (!config_path || !c.load(config_path)) e = std::string("cannot read config file ") + (config_path ? config_path : "");
    else {
        auto gains = [&](const char* name, AxisGains& g) {
            const std::string k = std::string("control.") + name;
            g.kp = c.num(k + "_kp", g.kp);
            g.kd = c.num(k + "_kd", g.kd);
            g.ki = c.num(k + "_ki", g.ki);
            g.imax = c.num(k + "_imax", g.imax);
        };
        h->rows = (int)c.num("tiles.rows", 1.f);
        h->cols = (int)c.num("tiles.cols", 1.f);
        if (h->rows < 1 || h->cols < 1) e = "tiles.rows / tiles.cols must be >= 1";
        gains("xy", h->cp.xy); gains("z", h->cp.z); gains("roll_pitch", h->cp.roll_pitch); gains("yaw", h->cp.yaw);
        const std::string file = c.path("network.file");
        const std::string backend = c.str("network.backend", "tensorrt");
        if (e.empty() && !file.empty()) {
            if (!h->net.load(file, backend, e)) e = "network.file " + file + ": " + e;
            else if (h->net.in_size() != 150 || h->net.out_size() != 8) e = "network.file " + file + ": not 150 -> 8";
            else h->have_net = true;
        }
    }
    if (!e.empty()) {
        if (err && err_len > 0) std::snprintf(err, (size_t)err_len, "%s", e.c_str());
        return nullptr;
    }
    h->n_tiles = h->rows * h->cols;
    h->scs.resize(h->n_tiles);
    for (auto& st : h->scs) scs_reset(&st);
    h->scs_idle.assign(h->n_tiles, 0);
    h->hall.resize(150 * h->n_tiles);
    h->pred.resize(150);
    h->uv.resize(48 * h->n_tiles);
    h->prev_ab.resize(48 * h->n_tiles);
    h->gn.configure(h->rows, h->cols);
    h->efilt.configure(DT, h->cp.deriv_alpha);
    h->ctl.configure(h->mp, DT);
    reset_sequence(h.get());
    return h.release();
}

MLC_API void mlc_destroy(MlcHandle* h) { delete h; }

MLC_API int mlc_tiles(MlcHandle* h) { return h ? h->n_tiles : 0; }

MLC_API int mlc_cycle(MlcHandle* h, const MlcTcInput* in, MlcTcOutput* out, MlcTcInfo* info)
{
    if (!h || !in || !out || !info) return -1;
    return cycle(h, in, out, info);
}

MLC_API int mlc_network_infer(MlcHandle* h, const float* in150, float* out8)
{
    if (!h || !in150 || !out8) return -1;
    if (!h->have_net) { h->err = "no network configured (network.file)"; return -1; }
    if (!h->net.infer(in150, out8)) { h->err = "pose network: " + h->net.last_error(); return -1; }
    return 8;
}

MLC_API const char* mlc_last_error(MlcHandle* h) { return h ? h->err.c_str() : "null handle"; }

}  // extern "C"
