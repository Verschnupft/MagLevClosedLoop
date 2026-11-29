#include "maglevcontrol/estimation/hall_field_model.hpp"

#include <cmath>
#include <numbers>

#include "maglevcontrol/estimation/cuboid_field.hpp"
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

JetVec3 cuboid_field(JetVec3 q, const Vec3& dimensions, const Vec3& polarization) {
  JetVec3 field;
  cuboid::field(q.data(), dimensions.data(), polarization.data(), field.data());
  return field;
}

}  // namespace

CuboidHallFieldModel::CuboidHallFieldModel(const PlantModel& plant)
    : magnets_(plant.magnets), counts_per_tesla_(plant.counts_per_tesla) {
  if (!require(plant.validate())) return;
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
