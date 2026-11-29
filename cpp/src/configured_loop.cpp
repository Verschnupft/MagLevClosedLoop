#include "maglevcontrol/configured_loop.hpp"

#include "maglevcontrol/estimation/gauss_newton.hpp"
#include "maglevcontrol/estimation/hall_field_model.hpp"
#include "maglevcontrol/filtering/kalman.hpp"
#include "maglevcontrol/filtering/low_pass_difference.hpp"

namespace maglevcontrol {

Status ConfiguredLoop::build_estimator(std::span<const unsigned char> network) {
  std::string_view kind;
  if (const Status read_kind = file_.word("estimator", kind); !read_kind.ok()) return read_kind;
  // Read for both estimators, so the file can switch the estimator with one line.
  GaussNewtonConfig config{};
  if (const Status read_config = read(file_, config); !read_config.ok()) return read_config;
  if (kind == "gauss_newton") {
    estimator_ = std::make_unique<GaussNewtonPoseEstimator>(plant_, config, std::make_unique<CuboidHallFieldModel>(plant_));
  } else if (kind == "neural") {
    NetworkFile description;
    if (const Status read_network_file = read_network(network, description); !read_network_file.ok())
      return read_network_file;
    std::unique_ptr<PoseDecoder> decoder;
    if (description.unit_vector_decoder)
      decoder = std::make_unique<UnitVectorPoseDecoder>(description.uz_from_tilt);
    else
      decoder = std::make_unique<DirectPoseDecoder>();
    estimator_ = std::make_unique<NeuralPoseEstimator>(plant_, std::make_unique<MlpNetwork>(std::move(description.layers)),
                                                       std::move(description.normalization), std::move(decoder));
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

Status ConfiguredLoop::init(std::string_view parameters, std::span<const unsigned char> network,
                            CoilFieldCompensation& compensation) {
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
  if (status.ok()) status = file_.numbers("initial_pose_mmdeg", std::span<double>(initial_pose_mmdeg_));
  if (status.ok()) status = file_.all_used();
  if (!status.ok()) return status;
  controller_ = std::make_unique<CascadedPidController>(controller, plant_.dt_s);
  actuation_ = std::make_unique<HalbachDqActuation>(plant_, actuation);
  return loop_.init(compensation, *estimator_, *motion_filter_, *controller_, *actuation_,
                    plant_.tile_count() * kHallValuesPerTile, plausibility, initial_pose_mmdeg_);
}

}  // namespace maglevcontrol
