// Small rotation helpers (row-major 3 x 3).
#pragma once
#include <cmath>

namespace mlc {

// C = A B^T
inline void mul_abt(const float* A, const float* B, float* C)
{
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            C[r * 3 + c] = A[r * 3] * B[c * 3] + A[r * 3 + 1] * B[c * 3 + 1] + A[r * 3 + 2] * B[c * 3 + 2];
}

// rotation vector (sin-scaled) of E: 0.5 vee(E - E^T)
inline void vee_skew(const float* E, float* v)
{
    v[0] = 0.5f * (E[7] - E[5]);
    v[1] = 0.5f * (E[2] - E[6]);
    v[2] = 0.5f * (E[3] - E[1]);
}

// R = Rz(yaw) Ry(pitch) Rx(roll), angles in degrees
inline void euler_R(const float* rpy_deg, float* R)
{
    const float d2r = 3.14159265358979323846f / 180.f;
    const float cr = std::cos(rpy_deg[0] * d2r), sr = std::sin(rpy_deg[0] * d2r);
    const float cp = std::cos(rpy_deg[1] * d2r), sp = std::sin(rpy_deg[1] * d2r);
    const float cy = std::cos(rpy_deg[2] * d2r), sy = std::sin(rpy_deg[2] * d2r);
    R[0] = cy * cp; R[1] = cy * sp * sr - sy * cr; R[2] = cy * sp * cr + sy * sr;
    R[3] = sy * cp; R[4] = sy * sp * sr + cy * cr; R[5] = sy * sp * cr - cy * sr;
    R[6] = -sp;     R[7] = cp * sr;                R[8] = cp * cr;
}

inline void R_euler(const float* R, float* rpy_deg)
{
    const float r2d = 180.f / 3.14159265358979323846f;
    rpy_deg[0] = std::atan2(R[7], R[8]) * r2d;
    rpy_deg[1] = std::atan2(-R[6], std::sqrt(R[0] * R[0] + R[3] * R[3])) * r2d;
    rpy_deg[2] = std::atan2(R[3], R[0]) * r2d;
}

// The APM4330 looks the same after a quarter turn about its z axis: rotate R in 90 deg steps about its own z axis to
// the copy closest to R_ref.
inline void nearest_quarter_turn(float* R, const float* R_ref)
{
    float best[9], cur[9], E[9];
    for (int i = 0; i < 9; ++i) best[i] = cur[i] = R[i];
    mul_abt(R_ref, cur, E);
    float best_tr = E[0] + E[4] + E[8];
    for (int k = 1; k < 4; ++k) {
        for (int r = 0; r < 3; ++r) {   // cur = cur Rz(90 deg)
            const float x = cur[r * 3], y = cur[r * 3 + 1];
            cur[r * 3] = y; cur[r * 3 + 1] = -x;
        }
        mul_abt(R_ref, cur, E);
        const float tr = E[0] + E[4] + E[8];
        if (tr > best_tr) { best_tr = tr; for (int i = 0; i < 9; ++i) best[i] = cur[i]; }
    }
    for (int i = 0; i < 9; ++i) R[i] = best[i];
}

// angular velocity of R_prev -> R_new over dt (world frame), clipped to 20 rad/s (outlier guard), into an EMA
inline void rate_filter(const float* R_new, const float* R_prev, float dt, float alpha, float* omega)
{
    const float max_rate = 20.0f;
    float E[9], v[3];
    mul_abt(R_new, R_prev, E);
    vee_skew(E, v);
    for (int i = 0; i < 3; ++i) {
        const float w = v[i] / dt;
        omega[i] += alpha * ((w < -max_rate ? -max_rate : (w > max_rate ? max_rate : w)) - omega[i]);
    }
}

}  // namespace mlc
