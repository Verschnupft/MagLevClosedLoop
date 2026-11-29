#include "maglevcontrol/estimation/cuda_gauss_newton.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "maglevcontrol/rotation.hpp"

namespace maglevcontrol {
namespace {

constexpr int kSensors = static_cast<int>(kSensorsPerTile);
constexpr int kRows = 3 * kSensors;
constexpr int kWarp = 32;
constexpr unsigned kFullMask = 0xffffffffu;
__constant__ const int kHallOrder[3] = {1, 0, 2};  // output [By, Bx, Bz]: world component per output column

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

// Forward-mode dual number in the three local coordinates of the field point.
struct J3 {
  double v;
  double d[3];
  __host__ __device__ J3(double value = 0.0) : v(value), d{0.0, 0.0, 0.0} {}  // NOLINT: implicit constants
};
__host__ __device__ J3 chain(const J3& a, double value, double derivative) {
  J3 r(value);
  for (int i = 0; i < 3; ++i) r.d[i] = derivative * a.d[i];
  return r;
}
__host__ __device__ J3 operator+(const J3& a, const J3& b) {
  J3 r(a.v + b.v);
  for (int i = 0; i < 3; ++i) r.d[i] = a.d[i] + b.d[i];
  return r;
}
__host__ __device__ J3 operator-(const J3& a, const J3& b) {
  J3 r(a.v - b.v);
  for (int i = 0; i < 3; ++i) r.d[i] = a.d[i] - b.d[i];
  return r;
}
__host__ __device__ J3 operator*(const J3& a, double b) { return chain(a, a.v * b, b); }
__host__ __device__ J3 operator*(double a, const J3& b) { return chain(b, a * b.v, a); }

// `cuboid::field` split into two halves. The eight cuboid corners split by parity into the set {mmm, ppm, pmp, mpp}
// (half 0) and {pmm, mpm, mmp, ppp} (half 1): every log argument of the formula is a product over one set, and the
// atan terms of one set share one sign. Each half evaluates its four corner distances, its three logs and its four atan
// terms per field component with the expressions of `cuboid::field`; the halves run in two warps (no divergence).
// Same formula; values agree with `cuboid::field` to rounding (different FMA contraction, about 1e-15 relative).
struct HalfField {
  J3 logs[3];
  J3 terms[3][4];  // half 0: atan_sum terms t0, t3, t5, t6; half 1: t1, t2, t4, t7
};

// Forward-mode dual number whose derivative entries are known to be zero outside the bit mask `M` (x = 1, y = 2,
// z = 4). It performs the J3 operations on the nonzero entries only; the skipped ones would add or multiply exact
// zeros. q_x, q_y, q_z each carry one entry, so the corner offsets need one instead of three.
template <int M>
struct SJ {
  double v;
  double d[3];
  __device__ SJ(double value = 0.0) : v(value), d{0.0, 0.0, 0.0} {}  // NOLINT: implicit constants
  __device__ J3 full() const {
    J3 r(v);
    for (int i = 0; i < 3; ++i) r.d[i] = (M >> i) & 1 ? d[i] : 0.0;
    return r;
  }
};
template <int A, int B>
__device__ SJ<A | B> operator+(const SJ<A>& a, const SJ<B>& b) {
  SJ<A | B> r(a.v + b.v);
  for (int i = 0; i < 3; ++i) {
    if ((A >> i) & (B >> i) & 1) r.d[i] = a.d[i] + b.d[i];
    else if ((A >> i) & 1) r.d[i] = a.d[i];
    else if ((B >> i) & 1) r.d[i] = b.d[i];
  }
  return r;
}
template <int A, int B>
__device__ SJ<A | B> operator-(const SJ<A>& a, const SJ<B>& b) {
  SJ<A | B> r(a.v - b.v);
  for (int i = 0; i < 3; ++i) {
    if ((A >> i) & (B >> i) & 1) r.d[i] = a.d[i] - b.d[i];
    else if ((A >> i) & 1) r.d[i] = a.d[i];
    else if ((B >> i) & 1) r.d[i] = -b.d[i];
  }
  return r;
}
template <int A>
__device__ SJ<A> sparse_chain(const SJ<A>& a, double value, double derivative) {
  SJ<A> r(value);
  for (int i = 0; i < 3; ++i)
    if ((A >> i) & 1) r.d[i] = derivative * a.d[i];
  return r;
}
template <int A>
__device__ SJ<A> operator-(const SJ<A>& a) { return sparse_chain(a, -a.v, -1.0); }
template <int A, int B>
__device__ SJ<A | B> operator*(const SJ<A>& a, const SJ<B>& b) {
  SJ<A | B> r(a.v * b.v);
  for (int i = 0; i < 3; ++i) {
    if ((A >> i) & (B >> i) & 1) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
    else if ((A >> i) & 1) r.d[i] = a.d[i] * b.v;
    else if ((B >> i) & 1) r.d[i] = a.v * b.d[i];
  }
  return r;
}
template <int A>
__device__ SJ<A> operator*(const SJ<A>& a, double b) { return sparse_chain(a, a.v * b, b); }
template <int A>
__device__ SJ<A> operator+(const SJ<A>& a, double b) { return a + SJ<0>(b); }
template <int A>
__device__ SJ<A> operator-(const SJ<A>& a, double b) { return a - SJ<0>(b); }
template <int A>
__device__ SJ<A> sqrt(const SJ<A>& a) {
  const double s = ::sqrt(a.v);
  return sparse_chain(a, s, 0.5 / s);
}
template <int A>
__device__ SJ<A> sparse_safe_log(const SJ<A>& value) {
  const SJ<A> a = value + SJ<0>(1e-20);
  return sparse_chain(a, ::log(a.v), 1.0 / a.v);
}
template <int A, int B>
__device__ SJ<A | B> sparse_atan2(const SJ<A>& y, const SJ<B>& x) {
  SJ<A | B> r(::atan2(y.v, x.v));
  const double denominator = x.v * x.v + y.v * y.v;
  for (int i = 0; i < 3; ++i) {
    if ((A >> i) & (B >> i) & 1) r.d[i] = (x.v * y.d[i] - y.v * x.d[i]) / denominator;
    else if ((A >> i) & 1) r.d[i] = (x.v * y.d[i]) / denominator;
    else if ((B >> i) & 1) r.d[i] = -(y.v * x.d[i]) / denominator;
  }
  return r;
}
// Same guard as `cuboid::safe_atan2`; the guarded denominator is a constant.
template <int A, int B>
__device__ J3 sparse_safe_atan2(const SJ<A>& n, const SJ<B>& d) {
  constexpr double kEpsAtan2 = 1e-14;
  if (n.v * n.v + d.v * d.v < kEpsAtan2)
    return sparse_atan2(n, SJ<0>(d.v >= 0.0 ? ::sqrt(kEpsAtan2) : -::sqrt(kEpsAtan2))).full();
  return sparse_atan2(n, d).full();
}

// `half_field` evaluates one half with sparse dual numbers: q_x, q_y, q_z each carry one derivative entry.
__device__ void half_field(const J3 q_in[3], const double dimensions[3], const double polarization[3], int half,
                                  HalfField& result) {
  SJ<1> qx(q_in[0].v);
  SJ<2> qy(q_in[1].v);
  SJ<4> qz(q_in[2].v);
  qx.d[0] = q_in[0].d[0];
  qy.d[1] = q_in[1].d[1];
  qz.d[2] = q_in[2].d[2];
  if (qx.v < 0) qx = -qx;
  if (qy.v > 0) qy = -qy;
  if (qz.v > 0) qz = -qz;
  const double a = dimensions[0] / 2, b = dimensions[1] / 2, c = dimensions[2] / 2;
  const SJ<1> xma = qx - a, xpa = qx + a, xma2 = xma * xma, xpa2 = xpa * xpa;
  const SJ<2> ymb = qy - b, ypb = qy + b, ymb2 = ymb * ymb, ypb2 = ypb * ypb;
  const SJ<4> zmc = qz - c, zpc = qz + c, zmc2 = zmc * zmc, zpc2 = zpc * zpc;
  const double jx = polarization[0], jy = polarization[1], jz = polarization[2];
  J3(&logs)[3] = result.logs;
  J3(&terms)[3][4] = result.terms;
  if (half == 0) {
    const SJ<7> mmm = sqrt(xma2 + ymb2 + zmc2), ppm = sqrt(xpa2 + ypb2 + zmc2), pmp = sqrt(xpa2 + ymb2 + zpc2),
                mpp = sqrt(xma2 + ypb2 + zpc2);
    if (jy != 0.0 || jz != 0.0) logs[0] = sparse_safe_log((xma + mmm) * (xpa + ppm) * (xpa + pmp) * (xma + mpp)).full();
    if (jx != 0.0 || jz != 0.0)
      logs[1] = sparse_safe_log((-ymb + mmm) * (-ypb + ppm) * (-ymb + pmp) * (-ypb + mpp)).full();
    if (jx != 0.0 || jy != 0.0)
      logs[2] = sparse_safe_log((-zmc + mmm) * (-zmc + ppm) * (-zpc + pmp) * (-zpc + mpp)).full();
    if (jx != 0.0) {
      terms[0][0] = sparse_safe_atan2(ymb * zmc, xma * mmm);
      terms[0][1] = sparse_safe_atan2(ypb * zmc, xpa * ppm);
      terms[0][2] = sparse_safe_atan2(ymb * zpc, xpa * pmp);
      terms[0][3] = sparse_safe_atan2(ypb * zpc, xma * mpp);
    }
    if (jy != 0.0) {
      terms[1][0] = sparse_safe_atan2(xma * zmc, ymb * mmm);
      terms[1][1] = sparse_safe_atan2(xpa * zmc, ypb * ppm);
      terms[1][2] = sparse_safe_atan2(xpa * zpc, ymb * pmp);
      terms[1][3] = sparse_safe_atan2(xma * zpc, ypb * mpp);
    }
    if (jz != 0.0) {
      terms[2][0] = sparse_safe_atan2(xma * ymb, zmc * mmm);
      terms[2][1] = sparse_safe_atan2(xpa * ypb, zmc * ppm);
      terms[2][2] = sparse_safe_atan2(xpa * ymb, zpc * pmp);
      terms[2][3] = sparse_safe_atan2(xma * ypb, zpc * mpp);
    }
  } else {
    const SJ<7> pmm = sqrt(xpa2 + ymb2 + zmc2), mpm = sqrt(xma2 + ypb2 + zmc2), mmp = sqrt(xma2 + ymb2 + zpc2),
                ppp = sqrt(xpa2 + ypb2 + zpc2);
    if (jy != 0.0 || jz != 0.0) logs[0] = sparse_safe_log((xpa + pmm) * (xma + mpm) * (xma + mmp) * (xpa + ppp)).full();
    if (jx != 0.0 || jz != 0.0)
      logs[1] = sparse_safe_log((-ymb + pmm) * (-ypb + mpm) * (ymb - mmp) * (ypb - ppp)).full();
    if (jx != 0.0 || jy != 0.0)
      logs[2] = sparse_safe_log((-zmc + pmm) * (zmc - mpm) * (-zpc + mmp) * (zpc - ppp)).full();
    if (jx != 0.0) {
      terms[0][0] = sparse_safe_atan2(ymb * zmc, xpa * pmm);
      terms[0][1] = sparse_safe_atan2(ypb * zmc, xma * mpm);
      terms[0][2] = sparse_safe_atan2(ymb * zpc, xma * mmp);
      terms[0][3] = sparse_safe_atan2(ypb * zpc, xpa * ppp);
    }
    if (jy != 0.0) {
      terms[1][0] = sparse_safe_atan2(xpa * zmc, ymb * pmm);
      terms[1][1] = sparse_safe_atan2(xma * zmc, ypb * mpm);
      terms[1][2] = sparse_safe_atan2(xma * zpc, ymb * mmp);
      terms[1][3] = sparse_safe_atan2(xpa * zpc, ypb * ppp);
    }
    if (jz != 0.0) {
      terms[2][0] = sparse_safe_atan2(xpa * ymb, zmc * pmm);
      terms[2][1] = sparse_safe_atan2(xma * ypb, zmc * mpm);
      terms[2][2] = sparse_safe_atan2(xma * ymb, zpc * mmp);
      terms[2][3] = sparse_safe_atan2(xpa * ypb, zpc * ppp);
    }
  }
}

// Combines both halves in the summation order of `cuboid::field`. `q` is the unflipped local position.
__device__ void combine_halves(const J3 q[3], const double polarization[3], const HalfField& a, const HalfField& b,
                               J3 out[3]) {
  const bool flip_x = q[0].v < 0, flip_y = q[1].v > 0, flip_z = q[2].v > 0;
  const double jx = polarization[0], jy = polarization[1], jz = polarization[2];
  const double sx = flip_x ? -1.0 : 1.0, sy = flip_y ? -1.0 : 1.0, sz = flip_z ? -1.0 : 1.0;
  out[0] = J3(0.0);
  out[1] = J3(0.0);
  out[2] = J3(0.0);
  if (jy != 0.0 || jz != 0.0) {
    const J3 ff2x = a.logs[0] - b.logs[0];
    out[1] = out[1] + ff2x * (-jz * sy * sz);
    out[2] = out[2] + ff2x * (-jy * sy * sz);
  }
  if (jx != 0.0 || jz != 0.0) {
    const J3 ff2y = a.logs[1] - b.logs[1];
    out[0] = out[0] + ff2y * (jz * sx * sz);
    out[2] = out[2] + ff2y * (jx * sx * sz);
  }
  if (jx != 0.0 || jy != 0.0) {
    const J3 ff2z = a.logs[2] - b.logs[2];
    out[0] = out[0] + ff2z * (jy * sx * sy);
    out[1] = out[1] + ff2z * (jx * sx * sy);
  }
  const double weight[3] = {jx, jy, jz};
  for (int k = 0; k < 3; ++k)
    if (weight[k] != 0.0) {
      const J3(&A)[4] = a.terms[k];
      const J3(&B)[4] = b.terms[k];
      out[k] = out[k] + weight[k] * (A[0] - B[0] - B[1] + A[1] - B[2] + A[2] + A[3] - B[3]);
    }
  constexpr double kInv4Pi = 1.0 / (4.0 * std::numbers::pi);
  for (int k = 0; k < 3; ++k) out[k] = out[k] * kInv4Pi;
}

struct DeviceMagnet {
  double offset[3];
  double dimensions[3];
  double polarization[3];
};

struct State {
  double pose[6];  // world pose, m and rad
  int done;
  int status;  // 0: ok, 1: rank-deficient Jacobian
};

// Host-written part of one estimate (pinned memory, one copy per graph launch).
struct EstimateInput {
  State state;                 // initial pose, done = status = 0
  double rotation[3][3];       // R of state.pose; the solver updates it with the pose
  double rotation_d[3][3][3];  // dR / d(roll, pitch, yaw)
  double measured[kRows];      // counts, window order
  int sensors[kSensors];       // flat sensor indices of the window
};

struct Workspace {
  EstimateInput input;
  double jacobian[kRows * 6];  // row-major
  double residual[kRows];
};

// R = Rz(yaw) Ry(pitch) Rx(roll) (`euler_to_rotation_matrix`) and dR / d(roll, pitch, yaw).
__host__ __device__ void rotation_with_derivatives(const double* angles, double r[3][3], double dr[3][3][3]) {
  const double sr = ::sin(angles[0]), cr = ::cos(angles[0]);
  const double sp = ::sin(angles[1]), cp = ::cos(angles[1]);
  const double sy = ::sin(angles[2]), cy = ::cos(angles[2]);
  const double rotation[3][3] = {{cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr},
                                 {sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr},
                                 {-sp, cp * sr, cp * cr}};
  const double d_roll[3][3] = {{0.0, cy * sp * cr + sy * sr, -cy * sp * sr + sy * cr},
                               {0.0, sy * sp * cr - cy * sr, -sy * sp * sr - cy * cr},
                               {0.0, cp * cr, -cp * sr}};
  const double d_pitch[3][3] = {{-cy * sp, cy * cp * sr, cy * cp * cr},
                                {-sy * sp, sy * cp * sr, sy * cp * cr},
                                {-cp, -sp * sr, -sp * cr}};
  const double d_yaw[3][3] = {{-sy * cp, -sy * sp * sr - cy * cr, -sy * sp * cr + cy * sr},
                              {cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr},
                              {0.0, 0.0, 0.0}};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      r[i][j] = rotation[i][j];
      dr[0][i][j] = d_roll[i][j];
      dr[1][i][j] = d_pitch[i][j];
      dr[2][i][j] = d_yaw[i][j];
    }
}

// Sums `N` values over the warp in one interleaved shuffle tree (independent chains run in parallel); all lanes get
// the sums.
template <int N>
__device__ void warp_sums(double (&values)[N]) {
  for (int offset = kWarp / 2; offset > 0; offset /= 2)
    for (int n = 0; n < N; ++n) values[n] += __shfl_down_sync(kFullMask, values[n], offset);
  for (int n = 0; n < N; ++n) values[n] = __shfl_sync(kFullMask, values[n], 0);
}

// Field row (world component `k` at the element `element`) and its pose Jacobian by the chain rule, from the local
// field `b` and gradient `g` at that element. q = R^T (e - t) - m, so dq/dt_i = -R[i][:], dq/dangle_a = dR_a^T (e - t).
__device__ void write_row(int row, int k, const double* element, const double b[3], const double g[3][3],
                          double counts_per_tesla, Workspace* w) {
  const double(*r)[3] = w->input.rotation;
  const double* pose = w->input.state.pose;
  double h[3];  // d (R b)_k / d q
  for (int l = 0; l < 3; ++l) h[l] = r[k][0] * g[0][l] + r[k][1] * g[1][l] + r[k][2] * g[2][l];
  double field = 0.0;
  for (int j = 0; j < 3; ++j) field += r[k][j] * b[j];
  double* jacobian = w->jacobian + 6 * row;
  for (int i = 0; i < 3; ++i) jacobian[i] = -(h[0] * r[i][0] + h[1] * r[i][1] + h[2] * r[i][2]) * counts_per_tesla;
  for (int a = 0; a < 3; ++a) {
    double value = 0.0;
    for (int j = 0; j < 3; ++j) value += w->input.rotation_d[a][k][j] * b[j];
    for (int l = 0; l < 3; ++l) {
      double dq = 0.0;
      for (int i = 0; i < 3; ++i) dq += (element[i] - pose[i]) * w->input.rotation_d[a][i][l];
      value += h[l] * dq;
    }
    jacobian[3 + a] = value * counts_per_tesla;
  }
  w->residual[row] = w->input.measured[row] - field * counts_per_tesla;
}

// Rows of one field point from its per-magnet items, summed over the magnets in a fixed order (deterministic).
// Exact model: the point is the Hall element of one window row. Fast field: the package centre of one window sensor;
// b(e) = b(c) + g(c) R^T (e - c) gives its three rows, with g(c) also used for the Jacobian.
__device__ void assemble_point(int point, bool fast_field, const double* elements, const double* centres,
                               int magnet_count, double counts_per_tesla, Workspace* w, const double* partial) {
  double sums[12] = {};
  for (int m = 0; m < magnet_count; ++m) {
    const double* item = partial + 12 * (static_cast<std::ptrdiff_t>(point) * magnet_count + m);
    for (int k = 0; k < 12; ++k) sums[k] += __ldcg(item + k);  // written by other blocks: bypass L1
  }
  double b[3], g[3][3];
  for (int j = 0; j < 3; ++j) {
    b[j] = sums[j];
    for (int l = 0; l < 3; ++l) g[j][l] = sums[3 + 3 * j + l];
  }
  if (!fast_field) {
    const int k = kHallOrder[point % 3];
    write_row(point, k, elements + 9 * static_cast<std::ptrdiff_t>(w->input.sensors[point / 3]) + 3 * k, b, g,
              counts_per_tesla, w);
    return;
  }
  const int index = w->input.sensors[point];
  const double* centre = centres + 3 * static_cast<std::ptrdiff_t>(index);
  for (int column = 0; column < 3; ++column) {
    const int k = kHallOrder[column];
    const double* element = elements + 9 * static_cast<std::ptrdiff_t>(index) + 3 * k;
    double shift[3];
    for (int l = 0; l < 3; ++l) {
      shift[l] = 0.0;
      for (int i = 0; i < 3; ++i) shift[l] += (element[i] - centre[i]) * w->input.rotation[i][l];
    }
    double shifted[3];
    for (int j = 0; j < 3; ++j) shifted[j] = b[j] + g[j][0] * shift[0] + g[j][1] * shift[1] + g[j][2] * shift[2];
    write_row(3 * point + column, k, element, shifted, g, counts_per_tesla, w);
  }
}

// One warp: Householder QR of [J | r] (as `solve_least_squares` on the CPU), back substitution, pose update, and the
// rotation of the new pose for the next iteration.
__device__ void solve(Workspace* w, double step_tolerance) {
  State& state = w->input.state;
  __shared__ double a[kRows][7];
  __shared__ double v[kRows];
  const int lane = static_cast<int>(threadIdx.x);
  for (int i = lane; i < kRows; i += kWarp) {
    for (int j = 0; j < 6; ++j) a[i][j] = __ldcg(w->jacobian + 6 * i + j);
    a[i][6] = __ldcg(w->residual + i);
  }
  __syncwarp();
  for (int k = 0; k < 6; ++k) {
    double norm2[1] = {0.0};
    for (int i = lane; i < kRows; i += kWarp)
      if (i >= k) norm2[0] += a[i][k] * a[i][k];
    warp_sums(norm2);
    const double norm = ::sqrt(norm2[0]);
    if (norm < 1e-300) {
      if (lane == 0) {
        state.status = 1;
        state.done = 1;
      }
      return;
    }
    const double alpha = -::copysign(norm, a[k][k]);
    // v.v and v.a_j for all remaining columns in one reduction.
    double dots[8] = {};
    for (int i = lane; i < kRows; i += kWarp)
      if (i >= k) {
        v[i] = i == k ? a[i][k] - alpha : a[i][k];
        dots[0] += v[i] * v[i];
        for (int j = k + 1; j < 7; ++j) dots[j - k] += v[i] * a[i][j];
      }
    warp_sums(dots);
    const double tau = 2.0 / dots[0];
    for (int i = lane; i < kRows; i += kWarp)
      if (i >= k)
        for (int j = k + 1; j < 7; ++j) a[i][j] -= dots[j - k] * tau * v[i];
    __syncwarp();
    if (lane == 0) a[k][k] = alpha;
    __syncwarp();
  }
  if (lane != 0) return;
  double x[6];
  double norm = 0.0;
  for (int i = 5; i >= 0; --i) {
    double value = a[i][6];
    for (int j = i + 1; j < 6; ++j) value -= a[i][j] * x[j];
    x[i] = value / a[i][i];
  }
  for (int i = 0; i < 6; ++i) {
    state.pose[i] += x[i];
    norm += x[i] * x[i];
  }
  rotation_with_derivatives(state.pose + 3, w->input.rotation, w->input.rotation_d);
  if (::sqrt(norm) < step_tolerance) state.done = 1;
}

// Copies the host-written input (mapped pinned memory, read over the bus) to the device workspace.
__global__ void load_input_kernel(const EstimateInput* host_input, Workspace* w) {
  constexpr int kWords = static_cast<int>(sizeof(EstimateInput) / sizeof(int));
  static_assert(sizeof(EstimateInput) % sizeof(int) == 0);
  const int* source = reinterpret_cast<const int*>(host_input);
  int* target = reinterpret_cast<int*>(&w->input);
  for (int i = static_cast<int>(threadIdx.x); i < kWords; i += static_cast<int>(blockDim.x)) target[i] = source[i];
}

// One Gauss-Newton iteration in one kernel. Each lane evaluates one (field point, magnet) item: the local field b and
// its gradient g[j][l] = d b_j / d q_l. The last item of a point assembles its rows; the last block solves.
// `counters`: one per point plus one for the blocks; zero between iterations.
__global__ void iteration_kernel(const DeviceMagnet* magnets, int magnet_count, const double* elements,
                                 const double* centres, bool fast_field, double counts_per_tesla,
                                 double step_tolerance, Workspace* w, double* partial, unsigned* counters,
                                 State* host_state) {
  // `host_state` (mapped pinned memory) is set for the last iteration only: it receives the result.
  if (w->input.state.done) {
    if (host_state != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
      *host_state = w->input.state;
      __threadfence_system();
    }
    return;
  }
  // Two warps per block work on the same 32 items: warp 0 with corner set A, warp 1 with corner set B.
  const int lane = static_cast<int>(threadIdx.x) % kWarp, half = static_cast<int>(threadIdx.x) / kWarp;
  const int per_sensor = fast_field ? 1 : 3, points = kSensors * per_sensor;
  const int item = static_cast<int>(blockIdx.x) * kWarp + lane;
  const bool active = item < points * magnet_count;
  const int point = item / magnet_count, m = item % magnet_count;
  J3 q[3], out[3];
  if (active) {
    const double* field_point =
        fast_field ? centres + 3 * static_cast<std::ptrdiff_t>(w->input.sensors[point])
                   : elements + 9 * static_cast<std::ptrdiff_t>(w->input.sensors[point / 3]) + 3 * kHallOrder[point % 3];
    const DeviceMagnet& magnet = magnets[m];
    for (int l = 0; l < 3; ++l) {
      double local = 0.0;
      for (int i = 0; i < 3; ++i) local += (field_point[i] - w->input.state.pose[i]) * w->input.rotation[i][l];
      q[l] = J3(local - magnet.offset[l]);
      q[l].d[l] = 1.0;
    }
  }
  __shared__ alignas(HalfField) unsigned char other_storage[kWarp * sizeof(HalfField)];
  HalfField* other = reinterpret_cast<HalfField*>(other_storage);
  HalfField mine;
  if (active) {
    half_field(q, magnets[m].dimensions, magnets[m].polarization, half, mine);
    if (half == 1) other[lane] = mine;
  }
  __syncthreads();
  if (half == 1) return;  // no __syncthreads below: warp 0 finishes alone
  if (active) combine_halves(q, magnets[m].polarization, mine, other[lane], out);
  if (active) {
    double* target = partial + 12 * static_cast<std::ptrdiff_t>(item);
    for (int j = 0; j < 3; ++j) {
      target[j] = out[j].v;
      for (int l = 0; l < 3; ++l) target[3 + 3 * j + l] = out[j].d[l];
    }
    __threadfence();
    if (atomicAdd(counters + point, 1u) == static_cast<unsigned>(magnet_count - 1)) {
      counters[point] = 0;
      assemble_point(point, fast_field, elements, centres, magnet_count, counts_per_tesla, w, partial);
    }
  }
  __threadfence();
  __syncwarp();
  __shared__ bool last_block;
  if (lane == 0) last_block = atomicAdd(counters + points, 1u) == gridDim.x - 1;
  __syncwarp();
  if (!last_block) return;
  if (lane == 0) counters[points] = 0;
  solve(w, step_tolerance);
  if (host_state != nullptr && lane == 0) {
    *host_state = w->input.state;
    __threadfence_system();
  }
}

// Busy-wait for the stream: lower and steadier latency than a blocking synchronize (the loop waits anyway).
void spin_wait(cudaStream_t stream, const char* what) {
  cudaError_t status;
  while ((status = cudaStreamQuery(stream)) == cudaErrorNotReady) {
  }
  check(status, what);
}

}  // namespace

struct CudaGaussNewtonPoseEstimator::Device {
  cudaStream_t stream = nullptr;
  cudaGraphExec_t graph = nullptr;
  DeviceMagnet* magnets = nullptr;
  double* elements = nullptr;
  double* centres = nullptr;
  double* partial = nullptr;
  unsigned* counters = nullptr;
  Workspace* workspace = nullptr;
  EstimateInput* host_input = nullptr;  // mapped pinned
  State* host_state = nullptr;          // mapped pinned

  ~Device() {
    if (graph != nullptr) cudaGraphExecDestroy(graph);
    if (stream != nullptr) cudaStreamDestroy(stream);
    for (void* pointer : {static_cast<void*>(magnets), static_cast<void*>(elements), static_cast<void*>(centres),
                          static_cast<void*>(partial), static_cast<void*>(counters), static_cast<void*>(workspace)})
      if (pointer != nullptr) cudaFree(pointer);
    if (host_input != nullptr) cudaFreeHost(host_input);
    if (host_state != nullptr) cudaFreeHost(host_state);
  }
};

CudaGaussNewtonPoseEstimator::CudaGaussNewtonPoseEstimator(const PlantModel& plant, const GaussNewtonConfig& config)
    : window_(plant),
      hall_values_(plant.sensor_positions_m.size() * 3),
      half_array_mm_{plant.array_width_m() * 500.0, plant.array_height_m() * 500.0},
      device_(std::make_unique<Device>()) {
  if (!require(window_.status()) || !require(config.max_iterations >= 1, "max_iterations must be at least 1")) return;
  try {
    create_device(plant, config);
  } catch (const std::exception& error) {
    device_error(error.what());
  }
}

Status CudaGaussNewtonPoseEstimator::device_error(const char* what) {
  error_ = what;
  status_ = {StatusCode::kDeviceError, error_.c_str()};
  return status_;
}

void CudaGaussNewtonPoseEstimator::create_device(const PlantModel& plant, const GaussNewtonConfig& config) {
  std::vector<DeviceMagnet> magnets;
  for (const auto& m : plant.magnets) {
    DeviceMagnet d{};
    for (int i = 0; i < 3; ++i) {
      d.offset[i] = m.offset_m[i];
      d.dimensions[i] = m.dimensions_m[i];
      d.polarization[i] = m.polarization_t[i];
    }
    magnets.push_back(d);
  }
  std::vector<double> elements, centres;
  for (const auto& sensor : plant.sensor_positions_m) {
    for (std::size_t c = 0; c < 3; ++c)
      for (std::size_t k = 0; k < 3; ++k) elements.push_back(sensor[k] + plant.sensor_element_offsets_m[c][k]);
    centres.insert(centres.end(), sensor.begin(), sensor.end());
  }

  Device& d = *device_;
  check(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking), "cudaStreamCreate");
  check(cudaMalloc(&d.magnets, magnets.size() * sizeof(DeviceMagnet)), "cudaMalloc");
  check(cudaMalloc(&d.elements, elements.size() * sizeof(double)), "cudaMalloc");
  check(cudaMalloc(&d.centres, centres.size() * sizeof(double)), "cudaMalloc");
  const int magnet_count = static_cast<int>(magnets.size());
  const int items = kSensors * (config.fast_field ? 1 : 3) * magnet_count;
  check(cudaMalloc(&d.partial, 12 * static_cast<std::size_t>(items) * sizeof(double)), "cudaMalloc");
  check(cudaMalloc(&d.workspace, sizeof(Workspace)), "cudaMalloc");
  check(cudaMalloc(&d.counters, (kRows + 1) * sizeof(unsigned)), "cudaMalloc");
  check(cudaMemset(d.counters, 0, (kRows + 1) * sizeof(unsigned)), "cudaMemset");
  // Mapped pinned memory: the kernels read the input and write the result over the bus, so the graph needs no copy
  // nodes (each costs more than a kernel launch).
  check(cudaHostAlloc(&d.host_input, sizeof(EstimateInput), cudaHostAllocMapped), "cudaHostAlloc");
  check(cudaHostAlloc(&d.host_state, sizeof(State), cudaHostAllocMapped), "cudaHostAlloc");
  EstimateInput* mapped_input = nullptr;
  State* mapped_state = nullptr;
  check(cudaHostGetDevicePointer(&mapped_input, d.host_input, 0), "cudaHostGetDevicePointer");
  check(cudaHostGetDevicePointer(&mapped_state, d.host_state, 0), "cudaHostGetDevicePointer");
  check(cudaMemcpy(d.magnets, magnets.data(), magnets.size() * sizeof(DeviceMagnet), cudaMemcpyHostToDevice), "cudaMemcpy");
  check(cudaMemcpy(d.elements, elements.data(), elements.size() * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy");
  check(cudaMemcpy(d.centres, centres.data(), centres.size() * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy");

  // One graph for one estimate: input load, all iterations (finished ones return at once), result to the host.
  cudaGraph_t graph = nullptr;
  const int field_blocks = (items + kWarp - 1) / kWarp;  // two warps per block of 32 items  // one warp per block spreads the FP64 work over all SMs
  check(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
  load_input_kernel<<<1, 256, 0, d.stream>>>(mapped_input, d.workspace);
  for (int iteration = 0; iteration < config.max_iterations; ++iteration) {
    State* result = iteration + 1 == config.max_iterations ? mapped_state : nullptr;
    iteration_kernel<<<field_blocks, 2 * kWarp, 0, d.stream>>>(d.magnets, magnet_count, d.elements, d.centres,
                                                           config.fast_field, plant.counts_per_tesla,
                                                           config.step_tolerance, d.workspace, d.partial, d.counters,
                                                           result);
  }
  check(cudaStreamEndCapture(d.stream, &graph), "cudaStreamEndCapture");
  const cudaError_t instantiated = cudaGraphInstantiate(&d.graph, graph, 0);
  cudaGraphDestroy(graph);
  check(instantiated, "cudaGraphInstantiate");
}

CudaGaussNewtonPoseEstimator::~CudaGaussNewtonPoseEstimator() = default;

Status CudaGaussNewtonPoseEstimator::estimate(std::span<const double> hall_counts, const Pose& prior_mmdeg,
                                              const Pose& initial_mmdeg, Pose& pose_mmdeg) {
  if (!status_.ok()) return status_;
  if (hall_counts.size() != hall_values_) return {StatusCode::kInvalidArgument, "Hall data size does not match the grid"};
  const SensorWindow::Selection window = window_.select(prior_mmdeg[0], prior_mmdeg[1]);
  EstimateInput& input = *device_->host_input;
  for (std::size_t s = 0; s < kSensorsPerTile; ++s) {
    input.sensors[s] = static_cast<int>(window.indices[s]);
    for (std::size_t k = 0; k < 3; ++k) input.measured[3 * s + k] = hall_counts[3 * window.indices[s] + k];
  }
  double* pose0 = input.state.pose;
  pose0[0] = (initial_mmdeg[0] - half_array_mm_[0]) / 1000.0;
  pose0[1] = (initial_mmdeg[1] - half_array_mm_[1]) / 1000.0;
  pose0[2] = initial_mmdeg[2] / 1000.0;
  for (std::size_t i = 3; i < 6; ++i) pose0[i] = deg_to_rad(initial_mmdeg[i]);
  input.state.done = 0;
  input.state.status = 0;
  rotation_with_derivatives(pose0 + 3, input.rotation, input.rotation_d);
  try {
    check(cudaGraphLaunch(device_->graph, device_->stream), "cudaGraphLaunch");
    spin_wait(device_->stream, "Gauss-Newton on the GPU");
  } catch (const std::exception& error) {
    return device_error(error.what());
  }
  const State& state = *device_->host_state;
  if (state.status != 0) return {StatusCode::kNumericalFailure, "rank-deficient Jacobian"};
  const double* pose = state.pose;
  pose_mmdeg = {pose[0] * 1000.0 + half_array_mm_[0], pose[1] * 1000.0 + half_array_mm_[1], pose[2] * 1000.0,
                rad_to_deg(pose[3]),       rad_to_deg(pose[4]),       rad_to_deg(pose[5])};
  return {};
}

}  // namespace maglevcontrol
