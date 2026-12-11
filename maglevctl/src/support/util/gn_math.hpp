// Math of the Gauss-Newton pose fit.
//
// Exact field of uniformly magnetised cuboids (Akoun-Yonnet form) plus its spatial gradient, computed in one
// pass with forward-mode dual numbers over the 3 local observer coordinates. The
// derivatives of the atan2/log terms are rational, so the gradient costs no extra
// transcendental calls. Header-only, no allocation.
#pragma once

#include <cmath>
#define PR_HD inline

namespace prm {

// Internal magnet record (8 floats): centre xyz in the mover frame (m), half sizes
// (m), J/(4*pi) (T), magnetisation axis (0/1/2) stored as float.
static const int MAG_STRIDE = 8;
// Hardware channel c of a sensor package measures world field component kHwComp[c]
// at element offset elem_offset[kHwComp[c]]: chip order [By, Bx, Bz].
PR_HD int hw_comp(int c) { return c == 0 ? 1 : (c == 1 ? 0 : 2); }

struct D3 { float v, x, y, z; };
PR_HD D3 operator+(D3 a, D3 b) { return {a.v + b.v, a.x + b.x, a.y + b.y, a.z + b.z}; }
PR_HD D3 operator-(D3 a, D3 b) { return {a.v - b.v, a.x - b.x, a.y - b.y, a.z - b.z}; }
PR_HD D3 operator-(D3 a) { return {-a.v, -a.x, -a.y, -a.z}; }
PR_HD D3 operator*(D3 a, D3 b) { return {a.v * b.v, a.x * b.v + a.v * b.x, a.y * b.v + a.v * b.y, a.z * b.v + a.v * b.z}; }
PR_HD D3 operator*(float s, D3 a) { return {s * a.v, s * a.x, s * a.y, s * a.z}; }
PR_HD D3 operator+(D3 a, float s) { return {a.v + s, a.x, a.y, a.z}; }
PR_HD D3 dsqrt(D3 a) {
    const float s = sqrtf(a.v), k = 0.5f / s;
    return {s, k * a.x, k * a.y, k * a.z};
}
// log(n1 n2 n3 n4 / (d1 d2 d3 d4)); derivative = sum f'/f
PR_HD D3 logratio(D3 n1, D3 n2, D3 n3, D3 n4, D3 d1, D3 d2, D3 d3, D3 d4) {
    const float v = logf((n1.v * n2.v * n3.v * n4.v) / (d1.v * d2.v * d3.v * d4.v));
    const float i1 = 1.f / n1.v, i2 = 1.f / n2.v, i3 = 1.f / n3.v, i4 = 1.f / n4.v;
    const float j1 = 1.f / d1.v, j2 = 1.f / d2.v, j3 = 1.f / d3.v, j4 = 1.f / d4.v;
    return {v,
            n1.x * i1 + n2.x * i2 + n3.x * i3 + n4.x * i4 - d1.x * j1 - d2.x * j2 - d3.x * j3 - d4.x * j4,
            n1.y * i1 + n2.y * i2 + n3.y * i3 + n4.y * i4 - d1.y * j1 - d2.y * j2 - d3.y * j3 - d4.y * j4,
            n1.z * i1 + n2.z * i2 + n3.z * i3 + n4.z * i4 - d1.z * j1 - d2.z * j2 - d3.z * j3 - d4.z * j4};
}
PR_HD D3 datan2(D3 n, D3 d) {
    const float v = atan2f(n.v, d.v), q = 1.f / (n.v * n.v + d.v * d.v), a = d.v * q, b = -n.v * q;
    return {v, a * n.x + b * d.x, a * n.y + b * d.y, a * n.z + b * d.z};
}
PR_HD D3 atansum(D3 a0, D3 a1, D3 b0, D3 b1, D3 c0, D3 c1, D3 d0, D3 d1,
                 D3 e0, D3 e1, D3 f0, D3 f1, D3 g0, D3 g1, D3 h0, D3 h1) {
    return datan2(a0, a1) - datan2(b0, b1) - datan2(c0, c1) + datan2(d0, d1)
         - datan2(e0, e1) + datan2(f0, f1) + datan2(g0, g1) - datan2(h0, h1);
}

// Field of one uniaxial cuboid at local offset (rx,ry,rz) from its centre.
// out[0..2] = B (local frame, T); out[3..11] = dB_i/dl_k row-major (T/m).
PR_HD void pair_field(const float* q, float rx, float ry, float rz, float* out) {
    const float a = q[3], b = q[4], c = q[5], J = q[6];
    const int ax = (int)q[7];
    const float sx = rx < 0.f ? -1.f : 1.f, sy = ry > 0.f ? -1.f : 1.f, sz = rz > 0.f ? -1.f : 1.f;
    const D3 x = {sx * rx, sx, 0.f, 0.f}, y = {sy * ry, 0.f, sy, 0.f}, z = {sz * rz, 0.f, 0.f, sz};
    const D3 xma = x + (-a), xpa = x + a, ymb = y + (-b), ypb = y + b, zmc = z + (-c), zpc = z + c;
    const D3 xma2 = xma * xma, xpa2 = xpa * xpa, ymb2 = ymb * ymb, ypb2 = ypb * ypb, zmc2 = zmc * zmc, zpc2 = zpc * zpc;
    const D3 mmm = dsqrt(xma2 + ymb2 + zmc2), pmp = dsqrt(xpa2 + ymb2 + zpc2);
    const D3 pmm = dsqrt(xpa2 + ymb2 + zmc2), mmp = dsqrt(xma2 + ymb2 + zpc2);
    const D3 mpm = dsqrt(xma2 + ypb2 + zmc2), ppp = dsqrt(xpa2 + ypb2 + zpc2);
    const D3 ppm = dsqrt(xpa2 + ypb2 + zmc2), mpp = dsqrt(xma2 + ypb2 + zpc2);
    D3 fx, fy, fz;
    if (ax == 0) {
        fx = atansum(ymb * zmc, xma * mmm, ymb * zmc, xpa * pmm, ypb * zmc, xma * mpm, ypb * zmc, xpa * ppm,
                     ymb * zpc, xma * mmp, ymb * zpc, xpa * pmp, ypb * zpc, xma * mpp, ypb * zpc, xpa * ppp);
        fy = (sx * sy) * logratio(-zmc + mmm, -zmc + ppm, -zpc + pmp, -zpc + mpp, -zmc + pmm, zmc - mpm, -zpc + mmp, zpc - ppp);
        fz = (sx * sz) * logratio(-ymb + mmm, -ypb + ppm, -ymb + pmp, -ypb + mpp, -ymb + pmm, -ypb + mpm, ymb - mmp, ypb - ppp);
    } else if (ax == 1) {
        fx = (sx * sy) * logratio(-zmc + mmm, -zmc + ppm, -zpc + pmp, -zpc + mpp, -zmc + pmm, zmc - mpm, -zpc + mmp, zpc - ppp);
        fy = atansum(xma * zmc, ymb * mmm, xpa * zmc, ymb * pmm, xma * zmc, ypb * mpm, xpa * zmc, ypb * ppm,
                     xma * zpc, ymb * mmp, xpa * zpc, ymb * pmp, xma * zpc, ypb * mpp, xpa * zpc, ypb * ppp);
        fz = (-sy * sz) * logratio(xma + mmm, xpa + ppm, xpa + pmp, xma + mpp, xpa + pmm, xma + mpm, xma + mmp, xpa + ppp);
    } else {
        fx = (sx * sz) * logratio(-ymb + mmm, -ypb + ppm, -ymb + pmp, -ypb + mpp, -ymb + pmm, -ypb + mpm, ymb - mmp, ypb - ppp);
        fy = (-sy * sz) * logratio(xma + mmm, xpa + ppm, xpa + pmp, xma + mpp, xpa + pmm, xma + mpm, xma + mmp, xpa + ppp);
        fz = atansum(xma * ymb, zmc * mmm, xpa * ymb, zmc * pmm, xma * ypb, zmc * mpm, xpa * ypb, zmc * ppm,
                     xma * ymb, zpc * mmp, xpa * ymb, zpc * pmp, xma * ypb, zpc * mpp, xpa * ypb, zpc * ppp);
    }
    out[0] = J * fx.v; out[1] = J * fy.v; out[2] = J * fz.v;
    out[3] = J * fx.x; out[4] = J * fx.y; out[5] = J * fx.z;
    out[6] = J * fy.x; out[7] = J * fy.y; out[8] = J * fy.z;
    out[9] = J * fz.x; out[10] = J * fz.y; out[11] = J * fz.z;
}

// Local (mover-frame) coordinates of a world point w relative to the pose: l = R^T (w - p).
PR_HD void to_local(const float* R, float wx, float wy, float wz, float* l) {
    l[0] = wx * R[0] + wy * R[3] + wz * R[6];
    l[1] = wx * R[1] + wy * R[4] + wz * R[7];
    l[2] = wx * R[2] + wy * R[5] + wz * R[8];
}

// One channel: world component e of the field at element position w (world, relative
// to the pose position), from the summed local field B (3) and gradient G (9).
// Returns the field value (T) and writes d(value)/d(dx,dy,dz, rotation vector) to jr[6].
// Pose perturbation: p' = p + dp, R' = (I + [w]x) R.
PR_HD float channel_row(const float* R, float wx, float wy, float wz, int e, const float* B, const float* G, float* jr) {
    float Bw[3], Gw[3][3];
    for (int i = 0; i < 3; ++i) {
        Bw[i] = R[i * 3] * B[0] + R[i * 3 + 1] * B[1] + R[i * 3 + 2] * B[2];
        for (int k = 0; k < 3; ++k) Gw[i][k] = R[i * 3] * G[k] + R[i * 3 + 1] * G[3 + k] + R[i * 3 + 2] * G[6 + k];
    }
    for (int m = 0; m < 3; ++m) jr[m] = -(Gw[e][0] * R[m * 3] + Gw[e][1] * R[m * 3 + 1] + Gw[e][2] * R[m * 3 + 2]);
    const float u[3][3] = {{0.f, -wz, wy}, {wz, 0.f, -wx}, {-wy, wx, 0.f}};                       // e_m x w
    const float cB[3][3] = {{0.f, -Bw[2], Bw[1]}, {Bw[2], 0.f, -Bw[0]}, {-Bw[1], Bw[0], 0.f}};    // e_m x B
    for (int m = 0; m < 3; ++m) {
        const float v0 = R[0] * u[m][0] + R[3] * u[m][1] + R[6] * u[m][2];
        const float v1 = R[1] * u[m][0] + R[4] * u[m][1] + R[7] * u[m][2];
        const float v2 = R[2] * u[m][0] + R[5] * u[m][1] + R[8] * u[m][2];
        jr[3 + m] = -(Gw[e][0] * v0 + Gw[e][1] * v1 + Gw[e][2] * v2) + cB[m][e];
    }
    return Bw[e];
}

PR_HD void rodrigues(float wx, float wy, float wz, float* Q) {
    const float th = sqrtf(wx * wx + wy * wy + wz * wz);
    if (th < 1e-12f) {
        Q[0] = 1.f; Q[1] = -wz; Q[2] = wy; Q[3] = wz; Q[4] = 1.f; Q[5] = -wx; Q[6] = -wy; Q[7] = wx; Q[8] = 1.f;
        return;
    }
    const float kx = wx / th, ky = wy / th, kz = wz / th, cs = cosf(th), sn = sinf(th), oc = 1.f - cs;
    Q[0] = cs + kx * kx * oc;      Q[1] = kx * ky * oc - kz * sn; Q[2] = kx * kz * oc + ky * sn;
    Q[3] = ky * kx * oc + kz * sn; Q[4] = cs + ky * ky * oc;      Q[5] = ky * kz * oc - kx * sn;
    Q[6] = kz * kx * oc - ky * sn; Q[7] = kz * ky * oc + kx * sn; Q[8] = cs + kz * kz * oc;
}

PR_HD void matmul3(const float* A, const float* B, float* C) {
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) C[r * 3 + c] = A[r * 3] * B[c] + A[r * 3 + 1] * B[3 + c] + A[r * 3 + 2] * B[6 + c];
}

// One Newton step of the polar decomposition, R <- R (3 I - R^T R) / 2: squares the deviation from orthogonality.
// Needed when R is carried from cycle to cycle (pose tracking): float32 products of rotations otherwise drift
// (0.4 deg after 40000 cycles of a roll).
PR_HD void reorthonormalize(float* R) {
    float S[9], T[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
            const float rtr = R[r] * R[c] + R[3 + r] * R[3 + c] + R[6 + r] * R[6 + c];   // (R^T R)[r][c]
            S[r * 3 + c] = 0.5f * ((r == c ? 3.f : 0.f) - rtr);
        }
    matmul3(R, S, T);
    for (int i = 0; i < 9; ++i) R[i] = T[i];
}

// APM4330 pose network output [x, y, z (m), uz (3), cos(4 yaw), sin(4 yaw)] -> p, R: R rotates the z axis onto uz
// (shortest rotation) after the yaw rotation about z.
PR_HD void features8_to_pose(const float* f, float* p, float* R) {
    p[0] = f[0]; p[1] = f[1]; p[2] = f[2];
    const float n = sqrtf(f[3] * f[3] + f[4] * f[4] + f[5] * f[5]);
    const float ux = f[3] / n, uy = f[4] / n, uz = f[5] / n;
    const float sxy = sqrtf(ux * ux + uy * uy);
    float S[9] = {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
    if (sxy >= 1e-9f) {
        const float ang = atan2f(sxy, uz);
        rodrigues(-uy / sxy * ang, ux / sxy * ang, 0.f, S);
    }
    const float yaw = 0.25f * atan2f(f[7], f[6]), c = cosf(yaw), s = sinf(yaw);
    const float Z[9] = {c, -s, 0.f, s, c, 0.f, 0.f, 0.f, 1.f};
    matmul3(S, Z, R);
}

// 6x6 SPD solve A d = g in float with symmetric diagonal scaling (keeps the mm/rad
// columns well conditioned). Returns false if the factorisation breaks down.
PR_HD bool solve6(float A[6][6], const float* g, float* d) {
    float sc[6], gs[6], L[6][6], y[6];
    for (int a = 0; a < 6; ++a) {
        if (!(A[a][a] > 0.f)) return false;
        sc[a] = 1.f / sqrtf(A[a][a]);
    }
    for (int a = 0; a < 6; ++a) {
        gs[a] = g[a] * sc[a];
        for (int b = 0; b < 6; ++b) A[a][b] *= sc[a] * sc[b];
    }
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j <= i; ++j) {
            float t = A[i][j];
            for (int q = 0; q < j; ++q) t -= L[i][q] * L[j][q];
            if (i == j) {
                if (!(t > 1e-12f)) return false;
                L[i][i] = sqrtf(t);
            } else {
                L[i][j] = t / L[j][j];
            }
        }
    for (int i = 0; i < 6; ++i) { float t = gs[i]; for (int q = 0; q < i; ++q) t -= L[i][q] * y[q]; y[i] = t / L[i][i]; }
    for (int i = 5; i >= 0; --i) { float t = y[i]; for (int q = i + 1; q < 6; ++q) t -= L[q][i] * d[q]; d[i] = t / L[i][i]; }
    for (int a = 0; a < 6; ++a) d[a] *= sc[a];
    return true;
}

PR_HD bool finite3(float a, float b, float c) {
    return a == a && b == b && c == c && fabsf(a) < 1e30f && fabsf(b) < 1e30f && fabsf(c) < 1e30f;
}

}  // namespace prm
