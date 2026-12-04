#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "maglevcontrol/config.hpp"
#include "maglevcontrol/estimation/neural.hpp"
#include "maglevcontrol/plant.hpp"
#include "maglevcontrol/status.hpp"

// Parameters for a host without Python. The Python adapter writes them from `ClosedLoopConfig`
// (`maglevclosedloop.parameters`); the host reads the files into memory and passes the bytes (no file access here).
namespace maglevcontrol {

// Text file, one `key = value` per line; `#` starts a comment. A value is one word or numbers separated by spaces.
// Status messages name the key; they stay valid until the next failing call.
class ParameterFile {
 public:
  Status parse(std::string_view text);  // copies the text
  Status numbers(std::string_view key, std::span<double> values);  // exactly values.size() numbers
  Status numbers(std::string_view key, std::vector<double>& values);  // one or more
  Status number(std::string_view key, double& value);
  Status integer(std::string_view key, int& value);
  Status word(std::string_view key, std::string_view& value);
  // Fails on a key that no read asked for (a typo or a value that has no effect).
  Status all_used();

 private:
  struct Entry {
    std::string_view key;
    std::string_view value;
    bool used = false;
  };
  Status find(std::string_view key, std::string_view& value);
  Status fail(std::string_view what, std::string_view key);

  std::string text_;
  std::vector<Entry> entries_;
  std::string error_;
};

// Readers of the stage configs (keys `plant.*`, `kalman.*`, `low_pass.*`, `gauss_newton.*`, `controller.*`,
// `actuation.*`, `plausibility.*`; the key names are the struct field names; `motion.*` as `MotionProfileConfig`).
Status read(ParameterFile& file, PlantModel& plant);
Status read(ParameterFile& file, KalmanConfig& config);
Status read(ParameterFile& file, LowPassConfig& config);
Status read(ParameterFile& file, GaussNewtonConfig& config);
Status read(ParameterFile& file, CascadedPidConfig& config);
Status read(ParameterFile& file, HalbachActuationConfig& config);
Status read(ParameterFile& file, PlausibilityConfig& config);
Status read(ParameterFile& file, MotionLimits& limits);

// CPU network of `NeuralPoseEstimator` as written by the adapter: little-endian binary, magic "MLCNET01", then
// uint32 layer count and per layer uint32 in_dim, out_dim, activation (`Activation` order), float32 weights
// (out_dim x in_dim, row-major) and bias; float32 input mean and std (150 each); uint32 output dim, float32 output
// mean and std; uint32 decoder (0 direct, 1 unit vector) and uz_from_tilt.
struct NetworkFile {
  std::vector<DenseLayer> layers;
  Normalization normalization;
  bool unit_vector_decoder = false;
  bool uz_from_tilt = false;
};
Status read_network(std::span<const unsigned char> bytes, NetworkFile& network);

}  // namespace maglevcontrol
