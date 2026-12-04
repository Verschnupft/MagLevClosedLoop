#include "maglevcontrol/configured_loop.hpp"

#include "maglevcontrol/estimation/gauss_newton.hpp"
#include "maglevcontrol/estimation/hall_field_model.hpp"
#include "maglevcontrol/filtering/kalman.hpp"
#include "maglevcontrol/filtering/low_pass_difference.hpp"

namespace maglevcontrol {
namespace {

Status make_neural_estimator(const PlantModel& plant, std::span<const unsigned char> network,
                             std::unique_ptr<NeuralPoseEstimator>& estimator) {
  NetworkFile description;
  if (const Status read_network_file = read_network(network, description); !read_network_file.ok())
    return read_network_file;
  std::unique_ptr<PoseDecoder> decoder;
  if (description.unit_vector_decoder)
    decoder = std::make_unique<UnitVectorPoseDecoder>(description.uz_from_tilt);
  else
    decoder = std::make_unique<DirectPoseDecoder>();
  estimator = std::make_unique<NeuralPoseEstimator>(plant, std::make_unique<MlpNetwork>(std::move(description.layers)),
                                                    std::move(description.normalization), std::move(decoder));
  return estimator->status();
}

}  // namespace

Status ConfiguredInitialPose::init(std::string_view parameters, std::span<const unsigned char> network) {
  int frames = 0;
  Status status = file_.parse(parameters);
  if (status.ok()) status = read(file_, plant_);
  if (status.ok()) status = file_.integer("initial_pose.frames", frames);
  if (status.ok()) status = make_neural_estimator(plant_, network, network_);
  if (!status.ok()) return status;
  estimator_ = std::make_unique<InitialPoseEstimator>(plant_, *network_, frames);
  return estimator_->status();
}

Status ConfiguredLoop::build_estimator(std::span<const unsigned char> network) {
  std::string_view kind;
  if (const Status read_kind = file_.word("estimator", kind); !read_kind.ok()) return read_kind;
  // Read for both estimators, so the file can switch the estimator with one line.
  GaussNewtonConfig config{};
  if (const Status read_config = read(file_, config); !read_config.ok()) return read_config;
  if (kind == "gauss_newton") {
    estimator_ = std::make_unique<GaussNewtonPoseEstimator>(plant_, config, std::make_unique<CuboidHallFieldModel>(plant_));
  } else if (kind == "neural") {
    std::unique_ptr<NeuralPoseEstimator> neural;
    if (const Status built = make_neural_estimator(plant_, network, neural); !built.ok()) return built;
    estimator_ = std::move(neural);
  } else {
    return {StatusCode::kInvalidArgument, "estimator must be gauss_newton or neural"};
  }
  return estimator_->status();
}

Status ConfiguredLoop::build_motion_filter() {
  std::string_view kind;
  if (const Status read_kind = file_.word("motion_filter", kind); !read_kind.ok()) return read_kind;
  if (kind == "kalman") {
    KalmanConfig kalman{};
    int control_input = 0;
    Status status = read(file_, kalman);
    if (status.ok()) status = file_.integer("kalman.control_input", control_input);
    if (!status.ok()) return status;
    motion_filter_ = std::make_unique<LinearKalmanFilter>(kalman, plant_.dt_s, control_input != 0 ? &plant_ : nullptr);
  } else if (kind == "low_pass") {
    LowPassConfig low_pass{};
    if (const Status read_low_pass = read(file_, low_pass); !read_low_pass.ok()) return read_low_pass;
    motion_filter_ = std::make_unique<LowPassDifferenceFilter>(low_pass, plant_.dt_s);
  } else {
    return {StatusCode::kInvalidArgument, "motion_filter must be kalman or low_pass"};
  }
  return motion_filter_->status();
}

Status ConfiguredLoop::build_reference() {
  MotionLimits limits{};
  std::vector<double> times_s, targets;
  Status status = read(file_, limits);
  if (status.ok()) status = file_.numbers("motion.target_times_s", times_s);
  if (status.ok()) status = file_.numbers("motion.target_offsets_mmdeg", targets);
  if (!status.ok()) return status;
  if (targets.size() != 6 * times_s.size())
    return {StatusCode::kInvalidArgument, "motion.target_offsets_mmdeg needs 6 values per target time"};
  std::vector<std::pair<double, Pose>> schedule;
  for (std::size_t i = 0; i < times_s.size(); ++i) {
    Pose target = initial_pose_mmdeg_;
    for (std::size_t k = 0; k < 6; ++k) target[k] += targets[6 * i + k];
    schedule.emplace_back(times_s[i], target);
  }
  reference_ = std::make_unique<ScheduledMotionProfile>(limits, initial_pose_mmdeg_, std::move(schedule));
  return reference_->status();
}

Status ConfiguredLoop::init(std::string_view parameters, std::span<const unsigned char> network,
                            CoilFieldCompensation& compensation, const Pose& initial_pose_mmdeg) {
  initial_pose_mmdeg_ = initial_pose_mmdeg;
  CascadedPidConfig controller{};
  HalbachActuationConfig actuation{};
  PlausibilityConfig plausibility{};
  // One after the other: a step runs only when the steps before succeeded.
  Status status = file_.parse(parameters);
  if (status.ok()) status = read(file_, plant_);
  if (status.ok()) status = build_estimator(network);
  if (status.ok()) status = build_motion_filter();
  if (status.ok()) status = read(file_, controller);
  if (status.ok()) status = read(file_, actuation);
  if (status.ok()) status = read(file_, plausibility);
  if (status.ok()) {
    int frames = 0;  // used by `ConfiguredInitialPose`
    status = file_.integer("initial_pose.frames", frames);
  }
  if (status.ok()) status = build_reference();
  if (status.ok()) status = file_.all_used();
  if (!status.ok()) return status;
  controller_ = std::make_unique<CascadedPidController>(controller, plant_.dt_s);
  actuation_ = std::make_unique<HalbachDqActuation>(plant_, actuation);
  return loop_.init(compensation, *estimator_, *motion_filter_, *controller_, *actuation_,
                    plant_.tile_count() * kHallValuesPerTile, plausibility, initial_pose_mmdeg_);
}

}  // namespace maglevcontrol
