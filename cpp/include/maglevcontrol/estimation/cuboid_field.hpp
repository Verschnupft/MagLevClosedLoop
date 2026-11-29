#pragma once

#include <cmath>
#include <numbers>

#if defined(__CUDACC__)
#define MLC_HOST_DEVICE __host__ __device__
#else
#define MLC_HOST_DEVICE
#endif

// Exact field of a homogeneously polarized cuboid (port of MagLevSim `cuboid_field_exact`), in tesla.
// `J` is double or a forward-mode dual number with `.v`, the arithmetic operators, sqrt, log and atan2 (found by ADL).
// One source for the CPU model and the CUDA kernel, so both evaluate the same formula.
namespace maglevcontrol::cuboid {

// Same guards as MagLevSim `cuboid_field_exact`.
template <class J>
MLC_HOST_DEVICE J safe_log(const J& value) {
  return log(value + J(1e-20));
}

template <class J>
MLC_HOST_DEVICE J safe_atan2(const J& n, const J& d) {
  constexpr double kEpsAtan2 = 1e-14;
  if (n.v * n.v + d.v * d.v < kEpsAtan2) return atan2(n, J(d.v >= 0.0 ? std::sqrt(kEpsAtan2) : -std::sqrt(kEpsAtan2)));
  return atan2(n, d);
}

template <class J>
MLC_HOST_DEVICE J atan_sum(const J (&t)[16]) {
  return safe_atan2(t[0], t[1]) - safe_atan2(t[2], t[3]) - safe_atan2(t[4], t[5]) + safe_atan2(t[6], t[7]) -
         safe_atan2(t[8], t[9]) + safe_atan2(t[10], t[11]) + safe_atan2(t[12], t[13]) - safe_atan2(t[14], t[15]);
}

// Field at the local position `q` (cuboid frame, m). Terms whose polarization component is zero are skipped; they
// contribute exactly zero.
template <class J>
MLC_HOST_DEVICE void field(J q[3], const double dimensions[3], const double polarization[3], J out[3]) {
  const bool flip_x = q[0].v < 0, flip_y = q[1].v > 0, flip_z = q[2].v > 0;
  if (flip_x) q[0] = -q[0];
  if (flip_y) q[1] = -q[1];
  if (flip_z) q[2] = -q[2];
  const double a = dimensions[0] / 2, b = dimensions[1] / 2, c = dimensions[2] / 2;
  const J xma = q[0] - a, xpa = q[0] + a, ymb = q[1] - b, ypb = q[1] + b, zmc = q[2] - c, zpc = q[2] + c;
  const J xma2 = xma * xma, xpa2 = xpa * xpa, ymb2 = ymb * ymb, ypb2 = ypb * ypb, zmc2 = zmc * zmc, zpc2 = zpc * zpc;
  const J mmm = sqrt(xma2 + ymb2 + zmc2), pmp = sqrt(xpa2 + ymb2 + zpc2), pmm = sqrt(xpa2 + ymb2 + zmc2),
          mmp = sqrt(xma2 + ymb2 + zpc2), mpm = sqrt(xma2 + ypb2 + zmc2), ppp = sqrt(xpa2 + ypb2 + zpc2),
          ppm = sqrt(xpa2 + ypb2 + zmc2), mpp = sqrt(xma2 + ypb2 + zpc2);

  const double jx = polarization[0], jy = polarization[1], jz = polarization[2];
  const double sx = flip_x ? -1.0 : 1.0, sy = flip_y ? -1.0 : 1.0, sz = flip_z ? -1.0 : 1.0;
  out[0] = J(0.0);
  out[1] = J(0.0);
  out[2] = J(0.0);
  if (jy != 0.0 || jz != 0.0) {
    const J ff2x = safe_log((xma + mmm) * (xpa + ppm) * (xpa + pmp) * (xma + mpp)) -
                   safe_log((xpa + pmm) * (xma + mpm) * (xma + mmp) * (xpa + ppp));
    out[1] = out[1] + ff2x * (-jz * sy * sz);
    out[2] = out[2] + ff2x * (-jy * sy * sz);
  }
  if (jx != 0.0 || jz != 0.0) {
    const J ff2y = safe_log((-ymb + mmm) * (-ypb + ppm) * (-ymb + pmp) * (-ypb + mpp)) -
                   safe_log((-ymb + pmm) * (-ypb + mpm) * (ymb - mmp) * (ypb - ppp));
    out[0] = out[0] + ff2y * (jz * sx * sz);
    out[2] = out[2] + ff2y * (jx * sx * sz);
  }
  if (jx != 0.0 || jy != 0.0) {
    const J ff2z = safe_log((-zmc + mmm) * (-zmc + ppm) * (-zpc + pmp) * (-zpc + mpp)) -
                   safe_log((-zmc + pmm) * (zmc - mpm) * (-zpc + mmp) * (zpc - ppp));
    out[0] = out[0] + ff2z * (jy * sx * sy);
    out[1] = out[1] + ff2z * (jx * sx * sy);
  }
  if (jx != 0.0) {
    const J t[16] = {ymb * zmc, xma * mmm, ymb * zmc, xpa * pmm, ypb * zmc, xma * mpm, ypb * zmc, xpa * ppm,
                     ymb * zpc, xma * mmp, ymb * zpc, xpa * pmp, ypb * zpc, xma * mpp, ypb * zpc, xpa * ppp};
    out[0] = out[0] + jx * atan_sum(t);
  }
  if (jy != 0.0) {
    const J t[16] = {xma * zmc, ymb * mmm, xpa * zmc, ymb * pmm, xma * zmc, ypb * mpm, xpa * zmc, ypb * ppm,
                     xma * zpc, ymb * mmp, xpa * zpc, ymb * pmp, xma * zpc, ypb * mpp, xpa * zpc, ypb * ppp};
    out[1] = out[1] + jy * atan_sum(t);
  }
  if (jz != 0.0) {
    const J t[16] = {xma * ymb, zmc * mmm, xpa * ymb, zmc * pmm, xma * ypb, zmc * mpm, xpa * ypb, zmc * ppm,
                     xma * ymb, zpc * mmp, xpa * ymb, zpc * pmp, xma * ypb, zpc * mpp, xpa * ypb, zpc * ppp};
    out[2] = out[2] + jz * atan_sum(t);
  }
  constexpr double kInv4Pi = 1.0 / (4.0 * std::numbers::pi);
  for (int k = 0; k < 3; ++k) out[k] = out[k] * kInv4Pi;
}

}  // namespace maglevcontrol::cuboid
