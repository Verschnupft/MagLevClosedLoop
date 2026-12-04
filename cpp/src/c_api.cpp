#include "maglevcontrol/c_api.h"

#include <algorithm>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include "maglevcontrol/actuation/halbach_dq.hpp"
#include "maglevcontrol/compensation/passthrough.hpp"
#include "maglevcontrol/configured_loop.hpp"
#include "maglevcontrol/control/cascaded_pid.hpp"
#include "maglevcontrol/control/imc.hpp"
#include "maglevcontrol/control_loop.hpp"
#include "maglevcontrol/estimation/gauss_newton.hpp"
#include "maglevcontrol/estimation/hall_field_model.hpp"
#include "maglevcontrol/estimation/neural.hpp"
#include "maglevcontrol/estimation/oracle.hpp"
#include "maglevcontrol/filtering/bandwidth.hpp"
#include "maglevcontrol/filtering/kalman.hpp"
#include "maglevcontrol/filtering/low_pass_difference.hpp"
#include "maglevcontrol/reference/piecewise_constant.hpp"
#include "maglevcontrol/reference/scheduled_motion.hpp"
#include "maglevcontrol/reference/trapezoidal_motion.hpp"
#ifdef MAGLEVCONTROL_HAS_CUDA
#include "maglevcontrol/estimation/cuda_gauss_newton.hpp"
#include "maglevcontrol/estimation/tensorrt_network.hpp"
#endif

namespace mc = maglevcontrol;

struct mlc_plant {
  mc::PlantModel model;
};
struct mlc_reference {
  std::shared_ptr<mc::Reference> stage;
};
struct mlc_compensation {
  std::shared_ptr<mc::CoilFieldCompensation> stage;
};
struct mlc_estimator {
  std::shared_ptr<mc::PoseEstimator> stage;
};
struct mlc_motion_filter {
  std::shared_ptr<mc::MotionFilter> stage;
};
struct mlc_controller {
  std::shared_ptr<mc::Controller> stage;
};
struct mlc_actuation {
  std::shared_ptr<mc::Actuation> stage;
};
struct mlc_control_loop {
  mc::ControlLoop loop;
};
struct mlc_configured_loop {
  mc::ConfiguredLoop loop;
};
struct mlc_configured_initial_pose {
  mc::ConfiguredInitialPose initial;
};

namespace {

thread_local std::string last_error;

template <class F>
int guarded(F&& body) {
  try {
    body();
    return 0;
  } catch (const std::exception& error) {
    last_error = error.what();
    return 1;
  }
}

template <class T, class F>
T* guarded_create(F&& body) {
  try {
    return body();
  } catch (const std::exception& error) {
    last_error = error.what();
    return nullptr;
  }
}

template <class T>
T& require(T* pointer) {
  if (pointer == nullptr) throw std::invalid_argument("null argument");
  return *pointer;
}

void ok(const mc::Status& status) {
  if (!status.ok()) throw std::runtime_error(status.message);
}

// A new stage whose constructor checks passed.
template <class T, class... Args>
std::shared_ptr<T> make_stage(Args&&... args) {
  auto stage = std::make_shared<T>(std::forward<Args>(args)...);
  ok(stage->status());
  return stage;
}

template <std::size_t N>
std::array<double, N> to_array(const double* values) {
  require(values);
  std::array<double, N> result{};
  std::copy(values, values + N, result.begin());
  return result;
}

template <std::size_t N>
void copy_out(const std::array<double, N>& values, double* out) {
  std::copy(values.begin(), values.end(), &require(out));
}

mc::KalmanConfig to_kalman(const mlc_kalman_config& c) {
  mc::KalmanConfig config;
  config.process_psd = to_array<6>(c.process_psd);
  config.measurement_std = to_array<6>(c.measurement_std);
  config.initial_rate_std = to_array<6>(c.initial_rate_std);
  config.initial_acceleration_std = to_array<6>(c.initial_acceleration_std);
  return config;
}

mlc_kalman_config from_kalman(const mc::KalmanConfig& config) {
  mlc_kalman_config c{};
  copy_out(config.process_psd, c.process_psd);
  copy_out(config.measurement_std, c.measurement_std);
  copy_out(config.initial_rate_std, c.initial_rate_std);
  copy_out(config.initial_acceleration_std, c.initial_acceleration_std);
  return c;
}

mc::CascadedPidConfig to_pid(const mlc_cascaded_pid_config& c) {
  mc::CascadedPidConfig config;
  config.position_kp_per_s = to_array<6>(c.position_kp_per_s);
  config.velocity_kp = to_array<6>(c.velocity_kp);
  config.velocity_ki = to_array<6>(c.velocity_ki);
  config.wrench_offset = to_array<6>(c.wrench_offset);
  return config;
}

mc::Activation to_activation(int activation) {
  switch (activation) {
    case MLC_IDENTITY: return mc::Activation::kIdentity;
    case MLC_RELU: return mc::Activation::kRelu;
    case MLC_GELU: return mc::Activation::kGelu;
    case MLC_SILU: return mc::Activation::kSilu;
    case MLC_ELU: return mc::Activation::kElu;
    case MLC_TANH: return mc::Activation::kTanh;
    case MLC_LEAKY_RELU: return mc::Activation::kLeakyRelu;
    default: throw std::invalid_argument("unknown activation");
  }
}

mlc_estimator* make_neural_estimator(const mlc_plant* plant, std::unique_ptr<mc::PoseNetwork> network,
                                     const float* input_mean, const float* input_std, const float* output_mean,
                                     const float* output_std, int decoder, int uz_from_tilt) {
  ok(network->status());
  const std::size_t inputs = network->input_dim(), outputs = network->output_dim();
  mc::Normalization normalization{{&require(input_mean), input_mean + inputs},
                                  {&require(input_std), input_std + inputs},
                                  {&require(output_mean), output_mean + outputs},
                                  {&require(output_std), output_std + outputs}};
  std::unique_ptr<mc::PoseDecoder> pose_decoder;
  if (decoder == MLC_DIRECT_DECODER)
    pose_decoder = std::make_unique<mc::DirectPoseDecoder>();
  else if (decoder == MLC_UNIT_VECTOR_DECODER)
    pose_decoder = std::make_unique<mc::UnitVectorPoseDecoder>(uz_from_tilt != 0);
  else
    throw std::invalid_argument("unknown decoder");
  return new mlc_estimator{make_stage<mc::NeuralPoseEstimator>(require(plant).model, std::move(network),
                                                               std::move(normalization), std::move(pose_decoder))};
}

#ifdef MAGLEVCONTROL_HAS_CUDA
mc::NetworkDescription to_network(const mlc_network_description& c) {
  mc::NetworkDescription description{};
  switch (c.kind) {
    case MLC_NETWORK_MLP: description.kind = mc::NetworkKind::kMlp; break;
    case MLC_NETWORK_GNN: description.kind = mc::NetworkKind::kGnn; break;
    case MLC_NETWORK_SET_TRANSFORMER: description.kind = mc::NetworkKind::kSetTransformer; break;
    case MLC_NETWORK_CNN: description.kind = mc::NetworkKind::kCnn; break;
    default: throw std::invalid_argument("unknown network kind");
  }
  if (c.cnn_layout != MLC_CNN_STAGGERED_10X5 && c.cnn_layout != MLC_CNN_CHECKERBOARD_ZERO_10X10)
    throw std::invalid_argument("unknown CNN input layout");
  description.activation = to_activation(c.activation);
  description.num_heads = c.num_heads;
  description.layer_norm = c.layer_norm != 0;
  description.residual = c.residual != 0;
  description.cnn_layout =
      c.cnn_layout == MLC_CNN_STAGGERED_10X5 ? mc::CnnInputLayout::kStaggered10x5 : mc::CnnInputLayout::kCheckerboardZero10x10;
  for (int i = 0; i < c.weight_count; ++i) {
    const auto& w = require(c.weights + i);
    if (w.rank < 1 || w.rank > 4) throw std::invalid_argument("network weight rank must be 1 to 4");
    mc::NetworkWeight weight;
    std::size_t count = 1;
    for (int k = 0; k < w.rank; ++k) {
      if (w.shape[k] < 1) throw std::invalid_argument("network weight has an empty axis");
      weight.shape.push_back(w.shape[k]);
      count *= static_cast<std::size_t>(w.shape[k]);
    }
    weight.values.assign(&require(w.values), w.values + count);
    description.weights.emplace(&require(w.name), std::move(weight));
  }
  return description;
}
#endif

std::size_t tiles(int tile_count) {
  if (tile_count < 1) throw std::invalid_argument("tile_count must be positive");
  return static_cast<std::size_t>(tile_count);
}

// One cycle of a ControlLoop or ConfiguredLoop. A stopped loop is a cycle result, not an error of the call.
template <class Loop>
void step_loop(Loop& loop, std::span<const double> hall, std::span<const double> currents, const double* reference,
               std::span<double> command, double* cycle_out, int* state_out) {
  mc::CycleResult result{};
  const mc::Status status = loop.step(hall, currents, to_array<6>(reference), command, result);
  if (status.code == mc::StatusCode::kInvalidArgument || status.code == mc::StatusCode::kNotInitialized) ok(status);
  last_error = status.message;
  double* out = &require(cycle_out);
  for (const auto* values : {&result.estimated_pose, &result.filtered_pose, &result.velocity, &result.wrench,
                             &result.achieved_wrench})
    out = std::copy(values->begin(), values->end(), out);
  int* state = &require(state_out);
  state[0] = static_cast<int>(status.code);
  state[1] = static_cast<int>(result.rejection);
  state[2] = result.rejected_cycles;
}

mc::TrapezoidalMotionProfile& motion_profile(const mlc_reference* reference) {
  auto* profile = dynamic_cast<mc::TrapezoidalMotionProfile*>(require(reference).stage.get());
  if (!profile) throw std::invalid_argument("reference is not a motion profile");
  return *profile;
}

}  // namespace

extern "C" {

const char* mlc_last_error(void) { return last_error.c_str(); }

mlc_plant* mlc_plant_create(const mlc_plant_config* config) {
  return guarded_create<mlc_plant>([&] {
    const auto& c = require(config);
    mc::PlantModel model;
    model.grid_rows = c.grid_rows;
    model.grid_cols = c.grid_cols;
    model.tile_size_m = c.tile_size_m;
    if (c.grid_rows < 1 || c.grid_cols < 1 || c.magnet_count < 1) throw std::invalid_argument("invalid plant sizes");
    const std::size_t sensors = model.tile_count() * mc::kSensorsPerTile, coils = model.tile_count() * mc::kCoilsPerTile;
    for (std::size_t i = 0; i < sensors; ++i) model.sensor_positions_m.push_back(to_array<3>(c.sensor_positions_m + 3 * i));
    for (std::size_t r = 0; r < 3; ++r) model.sensor_element_offsets_m[r] = to_array<3>(c.sensor_element_offsets_m + 3 * r);
    for (std::size_t i = 0; i < coils; ++i) {
      model.coil_centers_m.push_back(to_array<2>(c.coil_centers_m + 2 * i));
      model.coil_is_x.push_back(require(c.coil_is_x + i) != 0);
    }
    for (int i = 0; i < c.magnet_count; ++i)
      model.magnets.push_back({to_array<3>(c.magnet_offsets_m + 3 * i), to_array<3>(c.magnet_dimensions_m + 3 * i),
                               to_array<3>(c.magnet_polarizations_t + 3 * i)});
    model.counts_per_tesla = c.counts_per_tesla;
    model.coil_limit_incr = c.coil_limit_incr;
    model.mover_mass_kg = c.mover_mass_kg;
    model.inertia_kg_m2 = to_array<3>(c.inertia_kg_m2);
    model.linear_damping_N_s_per_m = to_array<3>(c.linear_damping_N_s_per_m);
    model.angular_damping_N_m_s_per_rad = to_array<3>(c.angular_damping_N_m_s_per_rad);
    model.gravity_m_s2 = to_array<3>(c.gravity_m_s2);
    model.com_offset_local_m = to_array<3>(c.com_offset_local_m);
    model.dt_s = c.dt_s;
    ok(model.validate());
    return new mlc_plant{std::move(model)};
  });
}
void mlc_plant_destroy(mlc_plant* plant) { delete plant; }

mlc_reference* mlc_piecewise_constant_reference_create(int count, const double* times_s, const double* poses) {
  return guarded_create<mlc_reference>([&] {
    std::vector<std::pair<double, mc::Pose>> schedule;
    for (int i = 0; i < count; ++i) schedule.emplace_back(require(times_s + i), to_array<6>(poses + 6 * i));
    return new mlc_reference{make_stage<mc::PiecewiseConstantReference>(std::move(schedule))};
  });
}
mlc_reference* mlc_trapezoidal_motion_profile_create(const mlc_motion_limits* limits, const double* initial_pose) {
  return guarded_create<mlc_reference>([&] {
    const auto& l = require(limits);
    const mc::MotionLimits config{to_array<6>(l.max_velocity), to_array<6>(l.acceleration), to_array<6>(l.deceleration)};
    return new mlc_reference{make_stage<mc::TrapezoidalMotionProfile>(config, to_array<6>(initial_pose))};
  });
}
mlc_reference* mlc_scheduled_motion_profile_create(const mlc_motion_limits* limits, const double* initial_pose,
                                                   int count, const double* times_s, const double* poses) {
  return guarded_create<mlc_reference>([&] {
    const auto& l = require(limits);
    const mc::MotionLimits config{to_array<6>(l.max_velocity), to_array<6>(l.acceleration), to_array<6>(l.deceleration)};
    std::vector<std::pair<double, mc::Pose>> targets;
    for (int i = 0; i < count; ++i) targets.emplace_back(require(times_s + i), to_array<6>(poses + 6 * i));
    return new mlc_reference{
        make_stage<mc::ScheduledMotionProfile>(config, to_array<6>(initial_pose), std::move(targets))};
  });
}
int mlc_motion_profile_move_to(mlc_reference* reference, const double* target, double time_s) {
  return guarded([&] { motion_profile(reference).move_to(to_array<6>(target), time_s); });
}
int mlc_motion_profile_done(const mlc_reference* reference, double time_s, int* done_out) {
  return guarded([&] { require(done_out) = motion_profile(reference).done(time_s) ? 1 : 0; });
}
int mlc_reference_pose(const mlc_reference* reference, double time_s, double* pose_out) {
  return guarded([&] { copy_out(require(reference).stage->pose_mmdeg(time_s), pose_out); });
}
void mlc_reference_destroy(mlc_reference* reference) { delete reference; }

mlc_compensation* mlc_no_coil_field_compensation_create(void) {
  return guarded_create<mlc_compensation>([] { return new mlc_compensation{std::make_shared<mc::NoCoilFieldCompensation>()}; });
}
int mlc_compensation_compensate(mlc_compensation* compensation, int tile_count, const double* hall_counts,
                                const double* coil_currents_abc, double* compensated_out) {
  return guarded([&] {
    const std::size_t hall = tiles(tile_count) * mc::kHallValuesPerTile, coils = tiles(tile_count) * mc::kCoilValuesPerTile;
    ok(require(compensation).stage->compensate({&require(hall_counts), hall}, {&require(coil_currents_abc), coils},
                                               {&require(compensated_out), hall}));
  });
}
void mlc_compensation_destroy(mlc_compensation* compensation) { delete compensation; }

mlc_estimator* mlc_gauss_newton_estimator_create(const mlc_plant* plant, int max_iterations, double step_tolerance) {
  return guarded_create<mlc_estimator>([&] {
    const mc::GaussNewtonConfig config{max_iterations, step_tolerance, false};
    const mc::PlantModel& model = require(plant).model;
    return new mlc_estimator{
        make_stage<mc::GaussNewtonPoseEstimator>(model, config, std::make_unique<mc::CuboidHallFieldModel>(model))};
  });
}
mlc_estimator* mlc_neural_estimator_create(const mlc_plant* plant, int layer_count, const mlc_dense_layer* layers,
                                           const float* input_mean, const float* input_std, const float* output_mean,
                                           const float* output_std, int decoder, int uz_from_tilt) {
  return guarded_create<mlc_estimator>([&] {
    if (layer_count < 1) throw std::invalid_argument("network has no layers");
    std::vector<mc::DenseLayer> dense;
    for (int i = 0; i < layer_count; ++i) {
      const auto& l = require(layers + i);
      if (l.in_dim < 1 || l.out_dim < 1) throw std::invalid_argument("invalid layer dimensions");
      const std::size_t in = static_cast<std::size_t>(l.in_dim), out = static_cast<std::size_t>(l.out_dim);
      const float* weights = &require(l.weights);
      const float* bias = &require(l.bias);
      dense.push_back({in, out, {weights, weights + in * out}, {bias, bias + out}, to_activation(l.activation)});
    }
    return make_neural_estimator(plant, std::make_unique<mc::MlpNetwork>(std::move(dense)), input_mean, input_std,
                                 output_mean, output_std, decoder, uz_from_tilt);
  });
}

int mlc_cuda_available(void) {
#ifdef MAGLEVCONTROL_HAS_CUDA
  return 1;
#else
  return 0;
#endif
}

mlc_estimator* mlc_cuda_gauss_newton_estimator_create(const mlc_plant* plant, int max_iterations, double step_tolerance,
                                                      int fast_field) {
  return guarded_create<mlc_estimator>([&]() -> mlc_estimator* {
#ifdef MAGLEVCONTROL_HAS_CUDA
    const mc::GaussNewtonConfig config{max_iterations, step_tolerance, fast_field != 0};
    return new mlc_estimator{make_stage<mc::CudaGaussNewtonPoseEstimator>(require(plant).model, config)};
#else
    (void)plant, (void)max_iterations, (void)step_tolerance, (void)fast_field;
    throw std::runtime_error("maglevcontrol was built without CUDA (MAGLEVCONTROL_CUDA=OFF)");
#endif
  });
}

mlc_estimator* mlc_tensorrt_neural_estimator_create(const mlc_plant* plant, const mlc_network_description* network,
                                                    const float* input_mean, const float* input_std,
                                                    const float* output_mean, const float* output_std, int decoder,
                                                    int uz_from_tilt) {
  return guarded_create<mlc_estimator>([&]() -> mlc_estimator* {
#ifdef MAGLEVCONTROL_HAS_CUDA
    return make_neural_estimator(plant, std::make_unique<mc::TensorRtNetwork>(to_network(require(network))),
                                 input_mean, input_std, output_mean, output_std, decoder, uz_from_tilt);
#else
    (void)plant, (void)network, (void)input_mean, (void)input_std, (void)output_mean, (void)output_std, (void)decoder,
        (void)uz_from_tilt;
    throw std::runtime_error("maglevcontrol was built without CUDA (MAGLEVCONTROL_CUDA=OFF)");
#endif
  });
}
mlc_estimator* mlc_oracle_estimator_create(void) {
  return guarded_create<mlc_estimator>([] { return new mlc_estimator{std::make_shared<mc::OracleEstimator>()}; });
}
int mlc_oracle_estimator_set_pose(mlc_estimator* estimator, const double* pose) {
  return guarded([&] {
    auto oracle = std::dynamic_pointer_cast<mc::OracleEstimator>(require(estimator).stage);
    if (!oracle) throw std::invalid_argument("estimator is not an oracle");
    oracle->set_true_pose(to_array<6>(pose));
  });
}
int mlc_estimator_estimate(mlc_estimator* estimator, int tile_count, const double* hall_counts, const double* prior,
                           const double* initial, double* pose_out) {
  return guarded([&] {
    const std::span<const double> hall(&require(hall_counts), tiles(tile_count) * mc::kHallValuesPerTile);
    mc::Pose pose{};
    ok(require(estimator).stage->estimate(hall, to_array<6>(prior), to_array<6>(initial), pose));
    copy_out(pose, pose_out);
  });
}
void mlc_estimator_destroy(mlc_estimator* estimator) { delete estimator; }

mlc_motion_filter* mlc_kalman_filter_create(const mlc_kalman_config* config, double dt_s, const mlc_plant* plant) {
  return guarded_create<mlc_motion_filter>([&] {
    const mc::PlantModel* model = plant == nullptr ? nullptr : &plant->model;  // the filter copies what it needs
    return new mlc_motion_filter{make_stage<mc::LinearKalmanFilter>(to_kalman(require(config)), dt_s, model)};
  });
}
mlc_motion_filter* mlc_low_pass_difference_filter_create(const mlc_low_pass_config* config, double dt_s) {
  return guarded_create<mlc_motion_filter>([&] {
    const mc::LowPassConfig low_pass{to_array<6>(require(config).cutoff_rad_s)};
    return new mlc_motion_filter{make_stage<mc::LowPassDifferenceFilter>(low_pass, dt_s)};
  });
}
int mlc_motion_filter_reset(mlc_motion_filter* filter, const double* initial_pose) {
  return guarded([&] { require(filter).stage->reset(to_array<6>(initial_pose)); });
}
int mlc_motion_filter_predict(mlc_motion_filter* filter, const double* input_wrench, double* pose_out) {
  return guarded([&] {
    const std::optional<mc::Wrench> input =
        input_wrench == nullptr ? std::nullopt : std::optional<mc::Wrench>(to_array<6>(input_wrench));
    copy_out(require(filter).stage->predict(input), pose_out);
  });
}
int mlc_motion_filter_update(mlc_motion_filter* filter, const double* pose, double* pose_out, double* velocity_out) {
  return guarded([&] {
    const std::optional<mc::Pose> measurement = pose == nullptr ? std::nullopt : std::optional<mc::Pose>(to_array<6>(pose));
    const mc::MotionEstimate estimate = require(filter).stage->update(measurement);
    copy_out(estimate.pose, pose_out);
    copy_out(estimate.velocity, velocity_out);
  });
}
void mlc_motion_filter_destroy(mlc_motion_filter* filter) { delete filter; }

mlc_controller* mlc_cascaded_pid_controller_create(const mlc_cascaded_pid_config* config, double dt_s) {
  return guarded_create<mlc_controller>(
      [&] { return new mlc_controller{make_stage<mc::CascadedPidController>(to_pid(require(config)), dt_s)}; });
}
int mlc_controller_reset(mlc_controller* controller) {
  return guarded([&] { require(controller).stage->reset(); });
}
int mlc_controller_compute(mlc_controller* controller, const double* pose, const double* velocity,
                           const double* reference, const double* achieved_wrench, double* wrench_out) {
  return guarded([&] {
    std::optional<mc::Wrench> achieved;
    if (achieved_wrench != nullptr) achieved = to_array<6>(achieved_wrench);
    copy_out(require(controller).stage->compute(to_array<6>(pose), to_array<6>(velocity), to_array<6>(reference), achieved),
             wrench_out);
  });
}
void mlc_controller_destroy(mlc_controller* controller) { delete controller; }

mlc_actuation* mlc_halbach_dq_actuation_create(const mlc_plant* plant, const mlc_halbach_actuation_config* config) {
  return guarded_create<mlc_actuation>([&] {
    const auto& c = require(config);
    mc::HalbachActuationConfig actuation;
    actuation.halbach_offset_large_mm = c.halbach_offset_large_mm;
    actuation.halbach_offset_small_mm = c.halbach_offset_small_mm;
    actuation.halbach_dims_mm = to_array<2>(c.halbach_dims_mm);
    actuation.coil_dims_mm = to_array<2>(c.coil_dims_mm);
    actuation.pole_pair_length_mm = c.pole_pair_length_mm;
    actuation.coil_ref_offset_mm = c.coil_ref_offset_mm;
    actuation.phi_offset_rad = to_array<2>(c.phi_offset_rad);
    actuation.force_k_xy_N_per_incr = c.force_k_xy_N_per_incr;
    actuation.force_k_z_poly = to_array<3>(c.force_k_z_poly);
    return new mlc_actuation{make_stage<mc::HalbachDqActuation>(require(plant).model, actuation)};
  });
}
int mlc_actuation_compute(mlc_actuation* actuation, int tile_count, const double* wrench, const double* pose,
                          double* command_out, double* achieved_wrench_out) {
  return guarded([&] {
    const std::span<double> command(&require(command_out), tiles(tile_count) * mc::kCoilValuesPerTile);
    mc::Wrench achieved{};
    ok(require(actuation).stage->compute(to_array<6>(wrench), to_array<6>(pose), command, achieved));
    copy_out(achieved, achieved_wrench_out);
  });
}
void mlc_actuation_destroy(mlc_actuation* actuation) { delete actuation; }

int mlc_imc_cascade_gains(const mlc_imc_tuning_config* tuning, const mlc_plant* plant, mlc_cascaded_pid_config* gains_out) {
  return guarded([&] {
    const auto& t = require(tuning);
    const mc::ImcTuningConfig config{to_array<6>(t.lambda_velocity_s), t.position_to_velocity_ratio,
                                     t.integral_time_to_lambda_ratio};
    const mc::CascadedPidConfig gains = mc::imc_cascade_gains(config, require(plant).model);
    auto& out = require(gains_out);
    copy_out(gains.position_kp_per_s, out.position_kp_per_s);
    copy_out(gains.velocity_kp, out.velocity_kp);
    copy_out(gains.velocity_ki, out.velocity_ki);
    copy_out(gains.wrench_offset, out.wrench_offset);
  });
}
int mlc_process_psd_for_bandwidth(const double* bandwidth_rad_s, const mlc_kalman_config* config, double dt_s,
                                  double* psd_out) {
  return guarded([&] { copy_out(mc::process_psd_for_bandwidth(to_array<6>(bandwidth_rad_s), to_kalman(require(config)), dt_s), psd_out); });
}
int mlc_kalman_config_for_controller(const mlc_kalman_config* config, const double* bandwidth_factor,
                                     const mlc_cascaded_pid_config* controller, const mlc_plant* plant,
                                     mlc_kalman_config* config_out) {
  return guarded([&] {
    const mc::KalmanConfig result = mc::kalman_config_for_controller(to_kalman(require(config)), to_array<6>(bandwidth_factor),
                                                                     to_pid(require(controller)), require(plant).model);
    require(config_out) = from_kalman(result);
  });
}
int mlc_low_pass_config_for_controller(const double* bandwidth_factor, const mlc_cascaded_pid_config* controller,
                                       const mlc_plant* plant, mlc_low_pass_config* config_out) {
  return guarded([&] {
    const mc::LowPassConfig result =
        mc::low_pass_config_for_controller(to_array<6>(bandwidth_factor), to_pid(require(controller)), require(plant).model);
    copy_out(result.cutoff_rad_s, require(config_out).cutoff_rad_s);
  });
}

mlc_control_loop* mlc_control_loop_create(void) {
  return guarded_create<mlc_control_loop>([] { return new mlc_control_loop{}; });
}
int mlc_control_loop_init(mlc_control_loop* loop, mlc_compensation* compensation, mlc_estimator* estimator,
                          mlc_motion_filter* motion_filter, mlc_controller* controller, mlc_actuation* actuation,
                          int tile_count, const mlc_plausibility_config* plausibility, const double* initial_pose) {
  return guarded([&] {
    const auto& p = require(plausibility);
    const mc::PlausibilityConfig config{p.max_hall_counts, to_array<2>(p.x_range_mm), to_array<2>(p.y_range_mm),
                                        to_array<2>(p.z_range_mm), p.max_tilt_deg, to_array<6>(p.max_innovation),
                                        p.max_rejected_cycles};
    ok(require(loop).loop.init(*require(compensation).stage, *require(estimator).stage, *require(motion_filter).stage,
                               *require(controller).stage, *require(actuation).stage,
                               tiles(tile_count) * mc::kHallValuesPerTile, config, to_array<6>(initial_pose)));
  });
}
int mlc_control_loop_reset(mlc_control_loop* loop, const double* initial_pose) {
  return guarded([&] { ok(require(loop).loop.reset(to_array<6>(initial_pose))); });
}
int mlc_control_loop_step(mlc_control_loop* loop, int tile_count, const double* hall_counts,
                          const double* coil_currents_abc, const double* reference, double* command_out,
                          double* cycle_out, int* state_out) {
  return guarded([&] {
    const std::size_t n = tiles(tile_count);
    require(loop);
    step_loop(loop->loop, {&require(hall_counts), n * mc::kHallValuesPerTile},
              {&require(coil_currents_abc), n * mc::kCoilValuesPerTile}, reference,
              {&require(command_out), n * mc::kCoilValuesPerTile}, cycle_out, state_out);
  });
}
void mlc_control_loop_destroy(mlc_control_loop* loop) { delete loop; }

mlc_configured_initial_pose* mlc_configured_initial_pose_create(const char* parameters, size_t parameters_size,
                                                                const unsigned char* network, size_t network_size) {
  return guarded_create<mlc_configured_initial_pose>([&] {
    auto created = std::make_unique<mlc_configured_initial_pose>();
    ok(created->initial.init({&require(parameters), parameters_size}, {&require(network), network_size}));
    return created.release();
  });
}
int mlc_configured_initial_pose_add(mlc_configured_initial_pose* initial, const double* hall_counts, int* done_out) {
  return guarded([&] {
    const std::size_t n = require(initial).initial.tile_count();
    bool done = false;
    ok(initial->initial.add({&require(hall_counts), n * mc::kHallValuesPerTile}, done));
    require(done_out) = done ? 1 : 0;
  });
}
int mlc_configured_initial_pose_pose(const mlc_configured_initial_pose* initial, double* pose_out) {
  return guarded([&] { copy_out(require(initial).initial.pose_mmdeg(), pose_out); });
}
void mlc_configured_initial_pose_destroy(mlc_configured_initial_pose* initial) { delete initial; }

mlc_configured_loop* mlc_configured_loop_create(const char* parameters, size_t parameters_size,
                                                const unsigned char* network, size_t network_size,
                                                mlc_compensation* compensation, const double* initial_pose) {
  return guarded_create<mlc_configured_loop>([&] {
    auto created = std::make_unique<mlc_configured_loop>();
    const std::span<const unsigned char> network_bytes =
        network == nullptr ? std::span<const unsigned char>() : std::span<const unsigned char>(network, network_size);
    ok(created->loop.init({&require(parameters), parameters_size}, network_bytes, *require(compensation).stage,
                          to_array<6>(initial_pose)));
    return created.release();
  });
}
int mlc_configured_loop_tile_count(const mlc_configured_loop* loop, int* tile_count_out) {
  return guarded([&] { require(tile_count_out) = static_cast<int>(require(loop).loop.plant().tile_count()); });
}
int mlc_configured_loop_reference_pose(const mlc_configured_loop* loop, double time_s, double* pose_out) {
  return guarded([&] { copy_out(require(loop).loop.reference().pose_mmdeg(time_s), pose_out); });
}
int mlc_configured_loop_reset(mlc_configured_loop* loop) {
  return guarded([&] { ok(require(loop).loop.reset()); });
}
int mlc_configured_loop_step(mlc_configured_loop* loop, const double* hall_counts, const double* coil_currents_abc,
                             const double* reference, double* command_out, double* cycle_out, int* state_out) {
  return guarded([&] {
    const std::size_t n = require(loop).loop.plant().tile_count();
    step_loop(loop->loop, {&require(hall_counts), n * mc::kHallValuesPerTile},
              {&require(coil_currents_abc), n * mc::kCoilValuesPerTile}, reference,
              {&require(command_out), n * mc::kCoilValuesPerTile}, cycle_out, state_out);
  });
}
void mlc_configured_loop_destroy(mlc_configured_loop* loop) { delete loop; }

}  // extern "C"
