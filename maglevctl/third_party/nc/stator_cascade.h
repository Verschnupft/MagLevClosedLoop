///////////////////////////////////////////////////////////////////////////////
// stator_cascade.h
//
// Cascade-R2 stator-field prediction: the coils' own field at the Hall sensors from the past coil commands
// (identified model, parameters in stator_model_cascade.h). No includes, no allocation.
//
// Per cycle k (Hall row k, commands of cycle k = the outputs computed from that Hall reading):
//   x_dq(k)  = sum_{l>=3} h[l] (d, q)(k - l)                      drive current loop in its rotating frame
//   c(k)     = sum_j w[j] R(phi(k - delay[j])) x_dq(k)            alpha = d cos - q sin, beta = d sin + q cos
//   pred(k)  = sum_r K_r (sum_m e_r[m] c(k - m))                  direct + eddy field (150 Hall increments)
// Call order in a cycle: scs_predict (before the pose estimate; needs commands up to k-1 only, taps 0..2
// are zero), then scs_push with the commands finally sent in this cycle.
///////////////////////////////////////////////////////////////////////////////
#pragma once

#define SCS_TAPS 24          // FIR length of the current loop and of the field-term filters (= SC_TAPS)
#define SCS_PHI_RING 8       // >= max(SC_DELAY) + 1
#define SCS_MAX_RANK 4

typedef struct StatorCascadeModel {
    const float* h;          // SCS_TAPS
    const float* w;          // ndelay
    const int* delay;        // ndelay
    int ndelay;
    int rank;
    const float* e;          // rank x SCS_TAPS
    const float* K;          // rank x 150 x 48 (columns alpha_1..24, beta_1..24)
} StatorCascadeModel;

typedef struct StatorCascadeState {
    float dq[SCS_TAPS][48];          // command rows (d_1..24, q_1..24 without the enable bit)
    float cph[SCS_PHI_RING][24];     // cos(phi) rows
    float sph[SCS_PHI_RING][24];     // sin(phi) rows
    float c[SCS_TAPS][48];           // c(k) rows
    int head_cmd, head_phi, head_c;  // next write position (newest row at head - 1)
} StatorCascadeState;

static inline void scs_reset(StatorCascadeState* s)
{
    for (int t = 0; t < SCS_TAPS; ++t)
        for (int i = 0; i < 48; ++i) { s->dq[t][i] = 0.0f; s->c[t][i] = 0.0f; }
    for (int t = 0; t < SCS_PHI_RING; ++t)
        for (int u = 0; u < 24; ++u) { s->cph[t][u] = 1.0f; s->sph[t][u] = 0.0f; }
    s->head_cmd = 0; s->head_phi = 0; s->head_c = 0;
}

// Commands finally sent in this cycle; cos/sin of the electrical angle phi = p / 65535 * 2 pi per unit.
static inline void scs_push(StatorCascadeState* s, const short* d, const short* q,
                            const float* cos_phi, const float* sin_phi)
{
    float* row = s->dq[s->head_cmd];
    for (int u = 0; u < 24; ++u) {
        row[u] = (float)d[u];
        row[24 + u] = (float)(q[u] & ~1);
        s->cph[s->head_phi][u] = cos_phi[u];
        s->sph[s->head_phi][u] = sin_phi[u];
    }
    s->head_cmd = (s->head_cmd + 1) % SCS_TAPS;
    s->head_phi = (s->head_phi + 1) % SCS_PHI_RING;
}

// Stator field (Hall increments, chip order) at the Hall reading of the current cycle.
static inline void scs_predict(StatorCascadeState* s, const StatorCascadeModel* m, float* pred)
{
    // 1. drive current loop in the d/q frame
    float x[48];
    for (int i = 0; i < 48; ++i) x[i] = 0.0f;
    for (int l = 3; l < SCS_TAPS; ++l) {
        const float hl = m->h[l];
        if (hl == 0.0f) continue;
        const float* row = s->dq[(s->head_cmd - l + SCS_TAPS) % SCS_TAPS];
        for (int i = 0; i < 48; ++i) x[i] += hl * row[i];
    }
    // 2. rotation with the delayed angles -> c(k), stored as the newest c row
    float* c = s->c[s->head_c];
    for (int u = 0; u < 48; ++u) c[u] = 0.0f;
    for (int j = 0; j < m->ndelay; ++j) {
        const int idx = (s->head_phi - m->delay[j] + 2 * SCS_PHI_RING) % SCS_PHI_RING;
        const float wj = m->w[j];
        for (int u = 0; u < 24; ++u) {
            const float cs = s->cph[idx][u], sn = s->sph[idx][u];
            c[u] += wj * (x[u] * cs - x[24 + u] * sn);
            c[24 + u] += wj * (x[u] * sn + x[24 + u] * cs);
        }
    }
    s->head_c = (s->head_c + 1) % SCS_TAPS;
    // 3. field terms: filter the c history, then the 150 x 48 matrices
    for (int ch = 0; ch < 150; ++ch) pred[ch] = 0.0f;
    for (int r = 0; r < m->rank && r < SCS_MAX_RANK; ++r) {
        float f[48];
        for (int i = 0; i < 48; ++i) f[i] = 0.0f;
        for (int t = 0; t < SCS_TAPS; ++t) {
            const float et = m->e[r * SCS_TAPS + t];
            const float* crow = s->c[(s->head_c - 1 - t + 2 * SCS_TAPS) % SCS_TAPS];
            for (int i = 0; i < 48; ++i) f[i] += et * crow[i];
        }
        const float* K = m->K + r * 150 * 48;
        for (int ch = 0; ch < 150; ++ch) {
            const float* kr = K + ch * 48;
            float acc = 0.0f;
            for (int i = 0; i < 48; ++i) acc += kr[i] * f[i];
            pred[ch] += acc;
        }
    }
}
