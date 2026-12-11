#include "support/util/gauss_newton.hpp"

#include <cmath>
#include <cstring>

#include "support/util/gn_math.hpp"
#include "third_party/nc/mover_field_apm4330.h"
#include "third_party/nc/single_tile_sensors.h"

namespace mlc {

static const int N_FIT = 24;                 // sensors nearest the mover used in the fit
static const int ITER_TRACK = 1;             // iterations per cycle while tracking
static const int ITER_START = 4;             // iterations when starting without a track
static const float MAX_STEP_TRACK = 0.002f;  // largest accepted correction per cycle while tracking (m)
static const float MAX_STEP_START = 0.01f;   // ... when starting (m)
const float GaussNewton::MAX_CHI2 = 1000.f;  // worse fit (chi^2 per channel) -> rejected
static const unsigned DROP_AFTER = 40;       // consecutive rejections before the track is dropped
static const float SIGMA[3] = {4.2f, 4.2f, 2.3f};   // Hall noise per channel [By, Bx, Bz], increments

GaussNewton::GaussNewton()
{
    for (unsigned m = 0; m < MOVER_N_MAGNETS; ++m) {   // centre, half size, J / 4 pi, axis
        const float* s = MOVER_MAGNETS + 8 * m;
        float* d = mag_ + 8 * m;
        for (int i = 0; i < 3; ++i) { d[i] = s[i]; d[3 + i] = 0.5f * s[3 + i]; }
        d[6] = s[6] / (4.0f * 3.14159265358979323846f);
        d[7] = s[7];
    }
}

void GaussNewton::configure(int rows, int cols)
{
    sensor_xy_.resize(2 * GK_N_SENSORS * rows * cols);
    for (int t = 0; t < rows * cols; ++t) {
        const float cx = ((float)(t % cols) + 0.5f - 0.5f * (float)cols) * 0.24f;   // tile centre, array centre = 0
        const float cy = (0.5f * (float)rows - (float)(t / cols) - 0.5f) * 0.24f;
        for (unsigned s = 0; s < GK_N_SENSORS; ++s) {
            sensor_xy_[2 * (t * GK_N_SENSORS + s)] = GK_SENSOR_XY[2 * s] + cx;
            sensor_xy_[2 * (t * GK_N_SENSORS + s) + 1] = GK_SENSOR_XY[2 * s + 1] + cy;
        }
    }
}

bool GaussNewton::fit(const float* hall, const float* p0, const float* R0, float* p, float* R)
{
    const bool start = !tracking_;
    const float* ps = start ? p0 : track_p_;
    const float* Rs = start ? R0 : track_R_;
    for (int i = 0; i < 3; ++i) p[i] = ps[i];
    for (int i = 0; i < 9; ++i) R[i] = Rs[i];
    float pstart[3] = {p[0], p[1], p[2]}, Rstart[9];
    std::memcpy(Rstart, R, sizeof Rstart);

    // the N_FIT sensors nearest the start position (sorted by distance; equal distance: lower index first)
    const float* xy = sensor_xy_.data();
    const int n_sensors = (int)sensor_xy_.size() / 2;
    int sel[N_FIT];
    float sd[N_FIT];
    int n_sel = 0;
    for (int t = 0; t < n_sensors; ++t) {
        const float dx = xy[2 * t] - p[0], dy = xy[2 * t + 1] - p[1], dd = dx * dx + dy * dy;
        if (n_sel == N_FIT && dd >= sd[N_FIT - 1]) continue;
        int k = n_sel < N_FIT ? n_sel++ : N_FIT - 1;
        for (; k > 0 && sd[k - 1] > dd; --k) { sd[k] = sd[k - 1]; sel[k] = sel[k - 1]; }
        sd[k] = dd; sel[k] = t;
    }

    float chi2 = 0.f;
    const bool ok = iterate(hall, sel, N_FIT, start ? ITER_START : ITER_TRACK, p, R, chi2);
    const float dx = p[0] - pstart[0], dy = p[1] - pstart[1], dz = p[2] - pstart[2];
    const bool accept = ok && std::sqrt(dx * dx + dy * dy + dz * dz) <= (start ? MAX_STEP_START : MAX_STEP_TRACK) &&
                        chi2 <= MAX_CHI2;
    if (accept) {
        for (int i = 0; i < 3; ++i) track_p_[i] = p[i];
        for (int i = 0; i < 9; ++i) track_R_[i] = R[i];
        tracking_ = true;
        n_rejected_ = 0;
    } else {
        for (int i = 0; i < 3; ++i) p[i] = pstart[i];
        for (int i = 0; i < 9; ++i) R[i] = Rstart[i];
        if (++n_rejected_ >= DROP_AFTER) reset();
    }
    return accept;
}

bool GaussNewton::iterate(const float* hall, const int* sel, int n, int n_iter, float* p, float* R, float& chi2) const
{
    const float* xy = sensor_xy_.data();
    float w[3];
    for (int c = 0; c < 3; ++c) w[c] = 1.f / (SIGMA[c] * SIGMA[c]);
    bool ok = true;
    chi2 = 0.f;
    for (int it = 0; it < n_iter && ok; ++it) {
        double A[6][6] = {}, g[6] = {}, rr = 0.0;
        for (int s = 0; s < n; ++s) {
            const int t = sel[s];
            const float fx = xy[2 * t], fy = xy[2 * t + 1];
            // field + gradient of all magnets at the sensor package centre (mover frame) ...
            float l0[3], v0[12] = {};
            prm::to_local(R, fx - p[0], fy - p[1], MOVER_SENSOR_Z_M - p[2], l0);
            for (unsigned m = 0; m < MOVER_N_MAGNETS; ++m) {
                const float* q = mag_ + 8 * m;
                float u[12];
                prm::pair_field(q, l0[0] - q[0], l0[1] - q[1], l0[2] - q[2], u);
                for (int i = 0; i < 12; ++i) v0[i] += u[i];
            }
            // ... shifted to each of its 3 Hall elements (offsets <= 0.13 mm) to first order
            for (int c = 0; c < 3; ++c) {
                const int e = prm::hw_comp(c);
                const float wx = fx + MOVER_ELEM_OFFSET[e * 3] - p[0], wy = fy + MOVER_ELEM_OFFSET[e * 3 + 1] - p[1],
                            wz = MOVER_SENSOR_Z_M + MOVER_ELEM_OFFSET[e * 3 + 2] - p[2];
                float l[3], v[12];
                prm::to_local(R, wx, wy, wz, l);
                const float dl[3] = {l[0] - l0[0], l[1] - l0[1], l[2] - l0[2]};
                for (int i = 0; i < 12; ++i) v[i] = v0[i];
                for (int i = 0; i < 3; ++i) v[i] += v0[3 + 3 * i] * dl[0] + v0[4 + 3 * i] * dl[1] + v0[5 + 3 * i] * dl[2];
                float jr[6];
                const float fe = prm::channel_row(R, wx, wy, wz, e, v, v + 3, jr);
                const float res = hall[3 * t + c] - MOVER_FIELD_SCALE * fe;
                double j6[6];
                for (int i = 0; i < 6; ++i) j6[i] = MOVER_FIELD_SCALE * jr[i];
                for (int x = 0; x < 6; ++x) {
                    for (int y = 0; y <= x; ++y) A[x][y] += w[c] * j6[x] * j6[y];
                    g[x] += w[c] * j6[x] * res;
                }
                rr += w[c] * (double)res * res;
            }
        }
        for (int x = 0; x < 6; ++x) for (int y = 0; y < x; ++y) A[y][x] = A[x][y];
        float Af[6][6], gf[6], d[6];
        for (int x = 0; x < 6; ++x) { gf[x] = (float)g[x]; for (int y = 0; y < 6; ++y) Af[x][y] = (float)A[x][y]; }
        chi2 = (float)(rr / (3.0 * n));
        ok = prm::solve6(Af, gf, d);
        if (ok) {
            float Q[9], Rn[9];
            prm::rodrigues(d[3], d[4], d[5], Q);
            prm::matmul3(Q, R, Rn);
            prm::reorthonormalize(Rn);
            const float pn[3] = {p[0] + d[0], p[1] + d[1], p[2] + d[2]};
            ok = prm::finite3(pn[0], pn[1], pn[2]) && prm::finite3(Rn[0], Rn[4], Rn[8]);
            if (ok) {
                for (int i = 0; i < 3; ++i) p[i] = pn[i];
                std::memcpy(R, Rn, sizeof Rn);
            }
        }
    }
    return ok;
}

}  // namespace mlc
