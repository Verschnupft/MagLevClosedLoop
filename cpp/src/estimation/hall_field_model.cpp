#include "maglevcontrol/estimation/hall_field_model.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

#include "maglevcontrol/rotation.hpp"

namespace maglevcontrol {
namespace {

// Forward-mode dual number with the derivatives with respect to the six world pose coordinates.
struct Jet {
  double v = 0.0;
  std::array<double, 6> d{};

  Jet() = default;
  Jet(double value) : v(value) {}  // NOLINT: implicit constants
  static Jet variable(double value, std::size_t index) {
    Jet jet(value);
    jet.d[index] = 1.0;
    return jet;
  }
};

Jet chain(const Jet& a, double value, double derivative) {
  Jet r(value);
  for (std::size_t i = 0; i < 6; ++i) r.d[i] = derivative * a.d[i];
  return r;
}
Jet operator+(const Jet& a, const Jet& b) {
  Jet r(a.v + b.v);
  for (std::size_t i = 0; i < 6; ++i) r.d[i] = a.d[i] + b.d[i];
  return r;
}
Jet operator-(const Jet& a, const Jet& b) {
  Jet r(a.v - b.v);
  for (std::size_t i = 0; i < 6; ++i) r.d[i] = a.d[i] - b.d[i];
  return r;
}
Jet operator-(const Jet& a) { return chain(a, -a.v, -1.0); }
Jet operator*(const Jet& a, const Jet& b) {
  Jet r(a.v * b.v);
  for (std::size_t i = 0; i < 6; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
  return r;
}
Jet operator*(const Jet& a, double b) { return chain(a, a.v * b, b); }
Jet operator*(double a, const Jet& b) { return chain(b, a * b.v, a); }
Jet& operator+=(Jet& a, const Jet& b) { return a = a + b; }
Jet sqrt(const Jet& a) {
  const double s = std::sqrt(a.v);
  return chain(a, s, 0.5 / s);
}
Jet log(const Jet& a) { return chain(a, std::log(a.v), 1.0 / a.v); }
Jet sin(const Jet& a) { return chain(a, std::sin(a.v), std::cos(a.v)); }
Jet cos(const Jet& a) { return chain(a, std::cos(a.v), -std::sin(a.v)); }
Jet atan2(const Jet& y, const Jet& x) {
  Jet r(std::atan2(y.v, x.v));
  const double denominator = x.v * x.v + y.v * y.v;
  for (std::size_t i = 0; i < 6; ++i) r.d[i] = (x.v * y.d[i] - y.v * x.d[i]) / denominator;
  return r;
}

using JetVec3 = std::array<Jet, 3>;

// Same guards as MagLevSim `cuboid_field_exact`.
Jet safe_log(const Jet& value) { return log(value + Jet(1e-20)); }
Jet safe_atan2(const Jet& n, const Jet& d) {
  constexpr double kEpsAtan2 = 1e-14;
  if (n.v * n.v + d.v * d.v < kEpsAtan2) return atan2(n, Jet(d.v >= 0.0 ? std::sqrt(kEpsAtan2) : -std::sqrt(kEpsAtan2)));
  return atan2(n, d);
}
Jet atan_sum(const std::array<Jet, 16>& t) {
  return safe_atan2(t[0], t[1]) - safe_atan2(t[2], t[3]) - safe_atan2(t[4], t[5]) + safe_atan2(t[6], t[7]) -
         safe_atan2(t[8], t[9]) + safe_atan2(t[10], t[11]) + safe_atan2(t[12], t[13]) - safe_atan2(t[14], t[15]);
}

// Exact field of a homogeneously polarized cuboid (port of MagLevSim `cuboid_field_exact`), in tesla.
// Terms whose polarization component is zero are skipped; they contribute exactly zero.
JetVec3 cuboid_field(JetVec3 q, const Vec3& dimensions, const Vec3& polarization) {
  const bool flip_x = q[0].v < 0, flip_y = q[1].v > 0, flip_z = q[2].v > 0;
  if (flip_x) q[0] = -q[0];
  if (flip_y) q[1] = -q[1];
  if (flip_z) q[2] = -q[2];
  const double a = dimensions[0] / 2, b = dimensions[1] / 2, c = dimensions[2] / 2;
  const Jet xma = q[0] - a, xpa = q[0] + a, ymb = q[1] - b, ypb = q[1] + b, zmc = q[2] - c, zpc = q[2] + c;
  const Jet xma2 = xma * xma, xpa2 = xpa * xpa, ymb2 = ymb * ymb, ypb2 = ypb * ypb, zmc2 = zmc * zmc, zpc2 = zpc * zpc;
  const Jet mmm = sqrt(xma2 + ymb2 + zmc2), pmp = sqrt(xpa2 + ymb2 + zpc2), pmm = sqrt(xpa2 + ymb2 + zmc2),
            mmp = sqrt(xma2 + ymb2 + zpc2), mpm = sqrt(xma2 + ypb2 + zmc2), ppp = sqrt(xpa2 + ypb2 + zpc2),
            ppm = sqrt(xpa2 + ypb2 + zmc2), mpp = sqrt(xma2 + ypb2 + zpc2);

  const double jx = polarization[0], jy = polarization[1], jz = polarization[2];
  const double sx = flip_x ? -1.0 : 1.0, sy = flip_y ? -1.0 : 1.0, sz = flip_z ? -1.0 : 1.0;
  JetVec3 field{};
  if (jy != 0.0 || jz != 0.0) {
    const Jet ff2x = safe_log((xma + mmm) * (xpa + ppm) * (xpa + pmp) * (xma + mpp)) -
                     safe_log((xpa + pmm) * (xma + mpm) * (xma + mmp) * (xpa + ppp));
    field[1] += ff2x * (-jz * sy * sz);
    field[2] += ff2x * (-jy * sy * sz);
  }
  if (jx != 0.0 || jz != 0.0) {
    const Jet ff2y = safe_log((-ymb + mmm) * (-ypb + ppm) * (-ymb + pmp) * (-ypb + mpp)) -
                     safe_log((-ymb + pmm) * (-ypb + mpm) * (ymb - mmp) * (ypb - ppp));
    field[0] += ff2y * (jz * sx * sz);
    field[2] += ff2y * (jx * sx * sz);
  }
  if (jx != 0.0 || jy != 0.0) {
    const Jet ff2z = safe_log((-zmc + mmm) * (-zmc + ppm) * (-zpc + pmp) * (-zpc + mpp)) -
                     safe_log((-zmc + pmm) * (zmc - mpm) * (-zpc + mmp) * (zpc - ppp));
    field[0] += ff2z * (jy * sx * sy);
    field[1] += ff2z * (jx * sx * sy);
  }
  if (jx != 0.0)
    field[0] += jx * atan_sum({ymb * zmc, xma * mmm, ymb * zmc, xpa * pmm, ypb * zmc, xma * mpm, ypb * zmc, xpa * ppm,
                               ymb * zpc, xma * mmp, ymb * zpc, xpa * pmp, ypb * zpc, xma * mpp, ypb * zpc, xpa * ppp});
  if (jy != 0.0)
    field[1] += jy * atan_sum({xma * zmc, ymb * mmm, xpa * zmc, ymb * pmm, xma * zmc, ypb * mpm, xpa * zmc, ypb * ppm,
                               xma * zpc, ymb * mmp, xpa * zpc, ymb * pmp, xma * zpc, ypb * mpp, xpa * zpc, ypb * ppp});
  if (jz != 0.0)
    field[2] += jz * atan_sum({xma * ymb, zmc * mmm, xpa * ymb, zmc * pmm, xma * ypb, zmc * mpm, xpa * ypb, zmc * ppm,
                               xma * ymb, zpc * mmp, xpa * ymb, zpc * pmp, xma * ypb, zpc * mpp, xpa * ypb, zpc * ppp});
  constexpr double kInv4Pi = 1.0 / (4.0 * std::numbers::pi);
  for (auto& component : field) component = component * kInv4Pi;
  return field;
}

}  // namespace

CuboidHallFieldModel::CuboidHallFieldModel(const PlantModel& plant)
    : magnets_(plant.magnets), counts_per_tesla_(plant.counts_per_tesla) {
  plant.validate();
  for (const auto& sensor : plant.sensor_positions_m) {
    std::array<Vec3, 3> elements{};
    for (std::size_t c = 0; c < 3; ++c)
      for (std::size_t k = 0; k < 3; ++k) elements[c][k] = sensor[k] + plant.sensor_element_offsets_m[c][k];
    elements_m_.push_back(elements);
  }
}

void CuboidHallFieldModel::linearize(const std::array<double, 6>& world_pose,
                                     const std::array<std::size_t, kSensorsPerTile>& sensors,
                                     std::span<double, kWindowValues> field, std::span<double> jacobian) const {
  std::array<Jet, 6> pose;
  for (std::size_t i = 0; i < 6; ++i) pose[i] = Jet::variable(world_pose[i], i);
  const Matrix3<Jet> rotation = euler_to_rotation_matrix(pose[3], pose[4], pose[5]);
  constexpr std::size_t kHallOrder[3] = {1, 0, 2};  // output [By, Bx, Bz]: world component per output column
  for (std::size_t s = 0; s < kSensorsPerTile; ++s) {
    for (std::size_t column = 0; column < 3; ++column) {
      const std::size_t component = kHallOrder[column];
      const Vec3& element = elements_m_[sensors[s]][component];  // the element that measures this component
      JetVec3 local{};
      for (std::size_t k = 0; k < 3; ++k)
        for (std::size_t i = 0; i < 3; ++i) local[k] += (Jet(element[i]) - pose[i]) * rotation[i][k];
      JetVec3 field_local{};
      for (const auto& magnet : magnets_) {
        const JetVec3 b = cuboid_field({local[0] - magnet.offset_m[0], local[1] - magnet.offset_m[1],
                                        local[2] - magnet.offset_m[2]},
                                       magnet.dimensions_m, magnet.polarization_t);
        for (std::size_t k = 0; k < 3; ++k) field_local[k] += b[k];
      }
      Jet world{};
      for (std::size_t k = 0; k < 3; ++k) world += rotation[component][k] * field_local[k];
      const std::size_t row = 3 * s + column;
      field[row] = world.v * counts_per_tesla_;
      if (!jacobian.empty())
        for (std::size_t i = 0; i < 6; ++i) jacobian[6 * row + i] = world.d[i] * counts_per_tesla_;
    }
  }
}

}  // namespace maglevcontrol
