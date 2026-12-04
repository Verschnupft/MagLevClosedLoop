#include "maglevcontrol/parameters.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace maglevcontrol {
namespace {

constexpr std::string_view kSpaces = " \t\r";

std::string_view trim(std::string_view text) {
  const auto begin = text.find_first_not_of(kSpaces);
  if (begin == std::string_view::npos) return {};
  return text.substr(begin, text.find_last_not_of(kSpaces) - begin + 1);
}

// Splits off the next space-separated token of `text`.
std::string_view next_token(std::string_view& text) {
  text = trim(text);
  const auto end = std::min(text.find_first_of(kSpaces), text.size());
  const std::string_view token = text.substr(0, end);
  text = text.substr(end);
  return token;
}

// Reads one key after the other and keeps the first failure.
struct Reader {
  ParameterFile& file;
  Status status{};

  Reader& operator()(std::string_view key, double& value) {
    if (status.ok()) status = file.number(key, value);
    return *this;
  }
  Reader& operator()(std::string_view key, int& value) {
    if (status.ok()) status = file.integer(key, value);
    return *this;
  }
  template <std::size_t N>
  Reader& operator()(std::string_view key, std::array<double, N>& values) {
    if (status.ok()) status = file.numbers(key, std::span<double>(values));
    return *this;
  }
};

template <std::size_t N>
std::vector<std::array<double, N>> rows(const std::vector<double>& values) {
  std::vector<std::array<double, N>> result(values.size() / N);
  for (std::size_t i = 0; i < result.size(); ++i)
    for (std::size_t k = 0; k < N; ++k) result[i][k] = values[N * i + k];
  return result;
}

class ByteReader {
 public:
  explicit ByteReader(std::span<const unsigned char> bytes) : bytes_(bytes) {}
  bool u32(std::uint32_t& value) { return copy(&value, sizeof(value)); }
  bool floats(std::size_t count, std::vector<float>& values) {
    if (count > (bytes_.size() - position_) / sizeof(float)) return false;  // before allocating
    values.resize(count);
    return copy(values.data(), count * sizeof(float));
  }
  bool magic(std::string_view expected) {
    if (expected.size() > bytes_.size() - position_ ||
        std::memcmp(bytes_.data() + position_, expected.data(), expected.size()) != 0)
      return false;
    position_ += expected.size();
    return true;
  }
  bool at_end() const { return position_ == bytes_.size(); }

 private:
  bool copy(void* target, std::size_t size) {
    if (size > bytes_.size() - position_) return false;
    std::memcpy(target, bytes_.data() + position_, size);
    position_ += size;
    return true;
  }

  std::span<const unsigned char> bytes_;
  std::size_t position_ = 0;
};

}  // namespace

Status ParameterFile::fail(std::string_view what, std::string_view key) {
  error_.assign(what);
  error_.append(key);
  return {StatusCode::kInvalidArgument, error_.c_str()};
}

Status ParameterFile::parse(std::string_view text) {
  text_.assign(text);
  entries_.clear();
  std::string_view rest = text_;
  while (!rest.empty()) {
    const auto end = rest.find('\n');
    std::string_view line = rest.substr(0, end);
    rest = end == std::string_view::npos ? std::string_view{} : rest.substr(end + 1);
    line = trim(line.substr(0, line.find('#')));
    if (line.empty()) continue;
    const auto equals = line.find('=');
    if (equals == std::string_view::npos) return fail("line without '=': ", line);
    const Entry entry{trim(line.substr(0, equals)), trim(line.substr(equals + 1))};
    if (entry.key.empty() || entry.value.empty()) return fail("empty key or value: ", line);
    for (const Entry& other : entries_)
      if (other.key == entry.key) return fail("duplicate key: ", entry.key);
    entries_.push_back(entry);
  }
  return {};
}

Status ParameterFile::find(std::string_view key, std::string_view& value) {
  for (Entry& entry : entries_)
    if (entry.key == key) {
      entry.used = true;
      value = entry.value;
      return {};
    }
  return fail("missing key: ", key);
}

Status ParameterFile::numbers(std::string_view key, std::vector<double>& values) {
  std::string_view text;
  if (const Status found = find(key, text); !found.ok()) return found;
  values.clear();
  while (!(text = trim(text)).empty()) {
    const std::string_view token = next_token(text);
    double value = 0.0;
    const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), value);
    if (error != std::errc{} || end != token.data() + token.size() || !std::isfinite(value))
      return fail("not a finite number in key ", key);
    values.push_back(value);
  }
  return {};
}

Status ParameterFile::numbers(std::string_view key, std::span<double> values) {
  std::vector<double> read;
  if (const Status found = numbers(key, read); !found.ok()) return found;
  if (read.size() != values.size()) return fail("wrong number of values in key ", key);
  std::copy(read.begin(), read.end(), values.begin());
  return {};
}

Status ParameterFile::number(std::string_view key, double& value) { return numbers(key, std::span<double>(&value, 1)); }

Status ParameterFile::integer(std::string_view key, int& value) {
  std::string_view text;
  if (const Status found = find(key, text); !found.ok()) return found;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) return fail("not an integer in key ", key);
  return {};
}

Status ParameterFile::word(std::string_view key, std::string_view& value) {
  if (const Status found = find(key, value); !found.ok()) return found;
  if (value.find_first_of(kSpaces) != std::string_view::npos) return fail("expected one word in key ", key);
  return {};
}

Status ParameterFile::all_used() {
  for (const Entry& entry : entries_)
    if (!entry.used) return fail("unknown key: ", entry.key);
  return {};
}

Status read(ParameterFile& file, PlantModel& plant) {
  Reader reader{file};
  reader("plant.grid_rows", plant.grid_rows)("plant.grid_cols", plant.grid_cols)("plant.tile_size_m", plant.tile_size_m);
  if (!reader.status.ok()) return reader.status;
  if (plant.grid_rows < 1 || plant.grid_cols < 1) return {StatusCode::kInvalidArgument, "grid must have at least one tile"};
  std::vector<double> sensors, offsets, coils, coil_is_x, magnet_offsets, magnet_dimensions, magnet_polarizations;
  for (const auto& [key, values] : {std::pair{"plant.sensor_positions_m", &sensors},
                                    std::pair{"plant.sensor_element_offsets_m", &offsets},
                                    std::pair{"plant.coil_centers_m", &coils}, std::pair{"plant.coil_is_x", &coil_is_x},
                                    std::pair{"plant.magnet_offsets_m", &magnet_offsets},
                                    std::pair{"plant.magnet_dimensions_m", &magnet_dimensions},
                                    std::pair{"plant.magnet_polarizations_t", &magnet_polarizations}})
    if (const Status found = file.numbers(key, *values); !found.ok()) return found;
  const std::size_t tiles = plant.tile_count();
  if (sensors.size() != tiles * kSensorsPerTile * 3 || offsets.size() != 9 || coils.size() != tiles * kCoilsPerTile * 2 ||
      coil_is_x.size() != tiles * kCoilsPerTile)
    return {StatusCode::kInvalidArgument, "sensor or coil arrays do not match the grid"};
  if (magnet_offsets.size() % 3 != 0 || magnet_dimensions.size() != magnet_offsets.size() ||
      magnet_polarizations.size() != magnet_offsets.size())
    return {StatusCode::kInvalidArgument, "magnet arrays must hold three values per magnet"};
  plant.sensor_positions_m = rows<3>(sensors);
  const auto element_offsets = rows<3>(offsets);
  std::copy(element_offsets.begin(), element_offsets.end(), plant.sensor_element_offsets_m.begin());
  plant.coil_centers_m = rows<2>(coils);
  plant.coil_is_x.assign(coil_is_x.size(), false);
  for (std::size_t i = 0; i < coil_is_x.size(); ++i) plant.coil_is_x[i] = coil_is_x[i] != 0.0;
  const auto magnet_offset_rows = rows<3>(magnet_offsets), dimension_rows = rows<3>(magnet_dimensions);
  const auto polarization_rows = rows<3>(magnet_polarizations);
  plant.magnets.clear();
  for (std::size_t i = 0; i < magnet_offset_rows.size(); ++i)
    plant.magnets.push_back({magnet_offset_rows[i], dimension_rows[i], polarization_rows[i]});
  reader("plant.counts_per_tesla", plant.counts_per_tesla)("plant.coil_limit_incr", plant.coil_limit_incr)(
      "plant.mover_mass_kg", plant.mover_mass_kg)("plant.inertia_kg_m2", plant.inertia_kg_m2)(
      "plant.linear_damping_N_s_per_m", plant.linear_damping_N_s_per_m)(
      "plant.angular_damping_N_m_s_per_rad", plant.angular_damping_N_m_s_per_rad)(
      "plant.gravity_m_s2", plant.gravity_m_s2)("plant.com_offset_local_m", plant.com_offset_local_m)(
      "plant.dt_s", plant.dt_s);
  if (!reader.status.ok()) return reader.status;
  return plant.validate();
}

Status read(ParameterFile& file, KalmanConfig& config) {
  return Reader{file}("kalman.process_psd", config.process_psd)("kalman.measurement_std", config.measurement_std)(
             "kalman.initial_rate_std", config.initial_rate_std)(
             "kalman.initial_acceleration_std", config.initial_acceleration_std)
      .status;
}

Status read(ParameterFile& file, LowPassConfig& config) {
  return Reader{file}("low_pass.cutoff_rad_s", config.cutoff_rad_s).status;
}

Status read(ParameterFile& file, GaussNewtonConfig& config) {
  config.fast_field = false;  // CUDA only
  return Reader{file}("gauss_newton.max_iterations", config.max_iterations)(
             "gauss_newton.step_tolerance", config.step_tolerance)
      .status;
}

Status read(ParameterFile& file, CascadedPidConfig& config) {
  return Reader{file}("controller.position_kp_per_s", config.position_kp_per_s)(
             "controller.velocity_kp", config.velocity_kp)("controller.velocity_ki", config.velocity_ki)(
             "controller.wrench_offset", config.wrench_offset)
      .status;
}

Status read(ParameterFile& file, HalbachActuationConfig& config) {
  return Reader{file}("actuation.halbach_offset_large_mm", config.halbach_offset_large_mm)(
             "actuation.halbach_offset_small_mm", config.halbach_offset_small_mm)(
             "actuation.halbach_dims_mm", config.halbach_dims_mm)("actuation.coil_dims_mm", config.coil_dims_mm)(
             "actuation.pole_pair_length_mm", config.pole_pair_length_mm)(
             "actuation.coil_ref_offset_mm", config.coil_ref_offset_mm)(
             "actuation.phi_offset_rad", config.phi_offset_rad)(
             "actuation.force_k_xy_N_per_incr", config.force_k_xy_N_per_incr)(
             "actuation.force_k_z_poly", config.force_k_z_poly)
      .status;
}

Status read(ParameterFile& file, PlausibilityConfig& config) {
  return Reader{file}("plausibility.max_hall_counts", config.max_hall_counts)(
             "plausibility.x_range_mm", config.x_range_mm)("plausibility.y_range_mm", config.y_range_mm)(
             "plausibility.z_range_mm", config.z_range_mm)("plausibility.max_tilt_deg", config.max_tilt_deg)(
             "plausibility.max_innovation", config.max_innovation)(
             "plausibility.max_rejected_cycles", config.max_rejected_cycles)
      .status;
}

Status read(ParameterFile& file, MotionLimits& limits) {
  return Reader{file}("motion.max_velocity_mmdeg_per_s", limits.max_velocity)(
             "motion.acceleration_mmdeg_per_s2", limits.acceleration)(
             "motion.deceleration_mmdeg_per_s2", limits.deceleration)
      .status;
}

Status read_network(std::span<const unsigned char> bytes, NetworkFile& network) {
  static_assert(std::endian::native == std::endian::little, "the network file is little-endian");
  const Status truncated{StatusCode::kInvalidArgument, "network file is truncated or malformed"};
  ByteReader reader(bytes);
  if (!reader.magic("MLCNET01")) return {StatusCode::kInvalidArgument, "not a network file (magic MLCNET01)"};
  std::uint32_t layer_count = 0;
  if (!reader.u32(layer_count) || layer_count == 0 || layer_count > 64) return truncated;
  network.layers.assign(layer_count, {});
  for (DenseLayer& layer : network.layers) {
    std::uint32_t in = 0, out = 0, activation = 0;
    if (!reader.u32(in) || !reader.u32(out) || !reader.u32(activation)) return truncated;
    if (activation > static_cast<std::uint32_t>(Activation::kLeakyRelu))
      return {StatusCode::kInvalidArgument, "unknown activation in the network file"};
    layer.in_dim = in;
    layer.out_dim = out;
    layer.activation = static_cast<Activation>(activation);
    if (!reader.floats(std::size_t{in} * out, layer.weights) || !reader.floats(out, layer.bias)) return truncated;
  }
  Normalization& n = network.normalization;
  std::uint32_t output_dim = 0, decoder = 0, uz_from_tilt = 0;
  if (!reader.floats(kSensorsPerTile * 3, n.input_mean) || !reader.floats(kSensorsPerTile * 3, n.input_std) ||
      !reader.u32(output_dim) || !reader.floats(output_dim, n.output_mean) || !reader.floats(output_dim, n.output_std) ||
      !reader.u32(decoder) || !reader.u32(uz_from_tilt) || !reader.at_end())
    return truncated;
  if (decoder > 1) return {StatusCode::kInvalidArgument, "unknown decoder in the network file"};
  network.unit_vector_decoder = decoder == 1;
  network.uz_from_tilt = uz_from_tilt != 0;
  return {};
}

}  // namespace maglevcontrol
