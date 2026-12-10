// maglevctl: one TwinCAT cycle (mlc_cycle) for the APM4330 on a rows x cols tile array (config [tiles]).
//   fixed: overheat check -> CoE state machine
//   stages (stages.hpp, chosen in the config, factory.cpp): compensation -> pose estimation -> sequence -> controller
//     -> actuation
//   fixed: d / q / phi (slew limit, coil cap, power limit) -> alphabeta, info area.
#include "../include/maglevctl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "config.hpp"
#include "factory.hpp"
#include "motion_profile.hpp"
#include "network.hpp"
#include "so3.hpp"

using namespace mlc;

namespace {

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
    Grid grid;
    MoverParams mp;
    Stages stages;
    Estimate est;

    // Kalman input: wrench of the last and the second-last cycle
    double wrench_prev[6] = {}, wrench_acting[6] = {};
    bool has_prev = false, has_acting = false;

    // module
    unsigned long long m_counter = 0;
    bool overheat = false;
    float max_error_mm = 0.f;   // [safety]; 0 = off
    bool tripped = false;

    // buffers, sized in mlc_create
    std::vector<float> hall, uv;
    std::vector<float> prev_ab;       // last sent current phasors per tile (alpha 0..23, beta 0..23), for the slew limit
};

// ── per-cycle parts ──────────────────────────────────────────────────────────────────────────────────────────────────
// drives off: the sequence starts again over the tile of the last good position
static void restart(MlcHandle* h)
{
    h->tripped = false;
    h->stages.pose->drives_off();
    h->has_prev = h->has_acting = false;
    h->stages.controller->reset();
    const float* p = h->stages.pose->hold_position();
    h->stages.sequence->reset(h->grid.x_mm(p[0]), h->grid.y_mm(p[1]));
}

static void zero_current(MlcHandle* h, MlcTcOutput* o, int16_t q)
{
    for (int i = 0; i < 24 * h->grid.tiles(); ++i) {
        o->d[i] = 0; o->q[i] = q; o->phi[i] = 0;
        o->alphabeta[2 * i] = 0; o->alphabeta[2 * i + 1] = q;   // phi = 0: alpha = d, beta = q
    }
    std::fill(h->prev_ab.begin(), h->prev_ab.end(), 0.f);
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
    const Grid& g = h->grid;
    const int nt = g.tiles();
    Stages& st = h->stages;
    ++h->m_counter;

    // 1. overheat check (fixed): zero current, drives off (q = 0) until every temperature is below the clear level
    bool cool = true;
    for (int i = 0; i < 6 * nt; ++i) {
        if (in->temps[i] > OVERHEAT_TEMP) h->overheat = true;
        if (in->temps[i] >= OVERHEAT_CLEAR_TEMP) cool = false;
    }
    if (cool && h->overheat) { h->overheat = false; h->m_counter = 0; }
    if (h->overheat) {
        h->m_counter = 0;
        restart(h);
        zero_current(h, out, 0);
        info->m_counter = h->m_counter;
        return 0;
    }

    // 2. CoE state machine (fixed): while not every tile is "operation enabled", step each tile's controlword every
    //    COE_WAIT cycles: 40 (fault) -> 131 (fault reset), 96 -> 6 (shutdown), 33 -> 7 (switch on), 35 -> 31 (enable
    //    operation), 4135 -> 31 (stays enabled)
    bool enabled = true;
    for (int t = 0; t < nt; ++t) enabled = enabled && in->statusflag[t] == STATUS_ENABLED;
    if (h->m_counter > COE_WAIT && !enabled) {
        h->m_counter = 0;
        restart(h);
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

    // 3. compensation: the command applied now is `out` as it came in
    float* hall = h->hall.data();
    st.compensation->compensate(in->hall_sens, out->d, out->q, out->phi, hall);

    // 4. pose and velocity
    if (!st.pose->update(hall, h->has_acting ? h->wrench_acting : nullptr, h->est, h->err)) {
        zero_current(h, out, enabled ? 1 : 0);
        return -1;
    }
    info->pos[0] = g.x_mm(h->est.p[0]);
    info->pos[1] = g.y_mm(h->est.p[1]);
    info->pos[2] = h->est.p[2] * 1000.f;
    R_euler(h->est.R, &info->pos[3]);

    // 5. sequence: restarts whenever the drives are not enabled
    bool control = false;
    float wrench_scale = 0.f;
    if (!enabled) restart(h);
    else control = st.sequence->step(info->pos, wrench_scale);
    const float* setpos = st.sequence->setpos();
    for (int i = 0; i < 6; ++i) info->setpos[i] = setpos[i];

    // safety (fixed): position error above [safety] max_error_mm -> zero current until the drives are enabled again
    if (control && h->max_error_mm > 0.f && !h->tripped) {
        for (int i = 0; i < 3; ++i)
            if (std::fabs(info->pos[i] - setpos[i]) > h->max_error_mm) {
                h->tripped = true;
                h->err = "safety: position error above max_error_mm, zero current until the drives are enabled again";
            }
    }
    if (h->tripped) control = false;

    // 6. controller -> wrench -> actuation -> coil currents
    float* uv = h->uv.data();
    bool ok = false;
    double applied[6] = {};
    if (control) {
        WtcInput w;
        Reference ref;
        ref.p[0] = g.x_m(setpos[0]);
        ref.p[1] = g.y_m(setpos[1]);
        ref.p[2] = setpos[2] * 0.001f;
        euler_R(&setpos[3], ref.R);
        const float* setvel = st.sequence->setvel();
        const float* setacc = st.sequence->setacc();
        if (setvel && setacc) {   // Euler rates -> world angular rates (the same map for the acceleration: small angles)
            const float d2r = 3.14159265358979323846f / 180.f;
            const float cp = std::cos(setpos[4] * d2r), sp = std::sin(setpos[4] * d2r);
            const float cy = std::cos(setpos[5] * d2r), sy = std::sin(setpos[5] * d2r);
            const float* src[2] = {setvel, setacc};
            float* lin[2] = {ref.vel, ref.acc};
            float* ang[2] = {ref.omega, ref.alpha};
            for (int k = 0; k < 2; ++k) {
                for (int i = 0; i < 3; ++i) lin[k][i] = src[k][i] * 0.001f;
                const float dr = src[k][3] * d2r, dp = src[k][4] * d2r, dy = src[k][5] * d2r;
                ang[k][0] = cy * cp * dr - sy * dp;
                ang[k][1] = sy * cp * dr + cy * dp;
                ang[k][2] = -sp * dr + dy;
            }
        }
        st.controller->step(h->est, ref, w.wrench);
        for (int i = 0; i < 6; ++i) w.wrench[i] *= wrench_scale;
        for (int i = 0; i < 3; ++i) {
            w.p[i] = h->est.p[i];
            w.com[i] = h->est.p[i] + h->est.R[3 * i + 2] * h->mp.com_z;
            w.vel[i] = h->est.vel[i];
            w.omega[i] = h->est.omega[i];
        }
        std::memcpy(w.R, h->est.R, sizeof w.R);
        w.rows = g.rows; w.cols = g.cols;
        ok = st.actuation->compute(w, uv);
        for (int i = 0; ok && i < 48 * nt; ++i) ok = std::isfinite(uv[i]);
        for (int i = 0; i < 6; ++i) applied[i] = w.wrench[i];
    }
    // Kalman input: the command of this cycle acts in the next one; the Hall data of a cycle show the second-last one
    for (int i = 0; i < 6; ++i) { h->wrench_acting[i] = h->wrench_prev[i]; h->wrench_prev[i] = applied[i]; }
    h->has_acting = h->has_prev;
    h->has_prev = ok;

    // 7. drive command (fixed): slew limit, coil cap, power limit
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
    return mlc_create_with(config_path, nullptr, err, err_len);
}

MLC_API MlcHandle* mlc_create_with(const char* config_path, const char* overrides, char* err, int err_len)
{
    std::unique_ptr<MlcHandle> h(new MlcHandle());
    std::string e;
    Config c;
    if (!config_path || !c.load(config_path)) e = std::string("cannot read config file ") + (config_path ? config_path : "");
    else {
        if (overrides) c.parse(overrides);
        h->grid.rows = (int)c.num("tiles.rows", 1.f);
        h->grid.cols = (int)c.num("tiles.cols", 1.f);
        h->max_error_mm = c.num("safety.max_error_mm", 0.f);
        if (h->grid.rows < 1 || h->grid.cols < 1) e = "tiles.rows / tiles.cols must be >= 1";
        else if (!make_stages(c, h->grid, h->mp, h->stages, e) && e.empty()) e = "stage configuration failed";
    }
    if (!e.empty()) {
        if (err && err_len > 0) std::snprintf(err, (size_t)err_len, "%s", e.c_str());
        return nullptr;
    }
    const int nt = h->grid.tiles();
    h->hall.resize(150 * nt);
    h->uv.resize(48 * nt);
    h->prev_ab.resize(48 * nt);
    restart(h.get());
    return h.release();
}

MLC_API void mlc_destroy(MlcHandle* h) { delete h; }

MLC_API int mlc_tiles(MlcHandle* h) { return h ? h->grid.tiles() : 0; }

MLC_API int mlc_cycle(MlcHandle* h, const MlcTcInput* in, MlcTcOutput* out, MlcTcInfo* info)
{
    if (!h || !in || !out || !info) return -1;
    return cycle(h, in, out, info);
}

// the pose estimation's network: the [estimator] network, or the template's start network ([network] file)
MLC_API int mlc_network_infer(MlcHandle* h, const float* in150, float* out8)
{
    if (!h || !in150 || !out8) return -1;
    Network* net = h->stages.pose->network();
    if (!net) { h->err = "no network configured (network.file, estimator.network)"; return -1; }
    if (!net->infer(in150, out8)) { h->err = "pose network: " + net->last_error(); return -1; }
    return 8;
}

MLC_API const char* mlc_last_error(MlcHandle* h) { return h ? h->err.c_str() : "null handle"; }

MLC_API int mlc_sequence_done(MlcHandle* h) { return h && h->stages.sequence->done() ? 1 : 0; }

struct MlcMotion {
    MotionProfile profile;
};

MLC_API MlcMotion* mlc_motion_create(const double* max_velocity, const double* max_acceleration, const double* max_jerk,
                                     const double* pose, char* err, int err_len)
{
    std::unique_ptr<MlcMotion> m(new MlcMotion());
    std::string e;
    if (!max_velocity || !max_acceleration || !max_jerk || !pose) e = "null argument";
    else if (m->profile.configure(max_velocity, max_acceleration, max_jerk, e)) m->profile.reset(pose);
    if (!e.empty()) {
        if (err && err_len > 0) std::snprintf(err, (size_t)err_len, "%s", e.c_str());
        return nullptr;
    }
    return m.release();
}

MLC_API void mlc_motion_destroy(MlcMotion* m) { delete m; }

MLC_API int mlc_motion_move_to(MlcMotion* m, const double* target)
{
    return m && target && m->profile.move_to(target) ? 0 : -1;
}

MLC_API int mlc_motion_step(MlcMotion* m, double dt_s, double* pose, double* velocity, double* acceleration)
{
    if (!m || !pose || !velocity || !acceleration) return -1;
    const int moving = m->profile.step(dt_s) ? 1 : 0;
    for (int i = 0; i < 6; ++i) {
        pose[i] = m->profile.pose()[i];
        velocity[i] = m->profile.velocity()[i];
        acceleration[i] = m->profile.acceleration()[i];
    }
    return moving;
}

}  // extern "C"
