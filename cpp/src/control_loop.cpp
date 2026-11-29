#include "maglevcontrol/control_loop.hpp"

#include <algorithm>
#include <cmath>

#include "maglevcontrol/rotation.hpp"

namespace maglevcontrol {
namespace {

// isfinite before any comparison: an ordered comparison with NaN raises the floating-point invalid exception, which a
// real-time host may trap.
bool finite(std::span<const double> values) {
  return std::all_of(values.begin(), values.end(), [](double value) { return std::isfinite(value); });
}

bool inside(double value, const Vec2& range) { return value >= range[0] && value <= range[1]; }

}  // namespace

Status ControlLoop::init(CoilFieldCompensation& compensation, PoseEstimator& estimator, MotionFilter& motion_filter,
                         Controller& controller, Actuation& actuation, std::size_t hall_value_count,
                         const PlausibilityConfig& plausibility, const Pose& initial_pose_mmdeg) {
  estimator_ = nullptr;
  const Checked* stages[] = {&compensation, &estimator, &motion_filter, &controller, &actuation};
  for (const Checked* stage : stages)
    if (!stage->status().ok()) return stage->status();
  if (hall_value_count == 0 || hall_value_count % kHallValuesPerTile != 0)
    return {StatusCode::kInvalidArgument, "Hall data must hold 150 values per tile"};
  if (plausibility.max_rejected_cycles < 1)
    return {StatusCode::kInvalidArgument, "max_rejected_cycles must be at least 1"};
  compensation_ = &compensation;
  estimator_ = &estimator;
  motion_filter_ = &motion_filter;
  controller_ = &controller;
  actuation_ = &actuation;
  plausibility_ = plausibility;
  compensated_.assign(hall_value_count, 0.0);
  return reset(initial_pose_mmdeg);
}

Status ControlLoop::reset(const Pose& initial_pose_mmdeg) {
  if (!initialized()) return {StatusCode::kNotInitialized, "ControlLoop::init was not called"};
  motion_filter_->reset(initial_pose_mmdeg);
  controller_->reset();
  pose_ = initial_pose_mmdeg;
  rejected_cycles_ = 0;
  stopped_ = {};
  achieved_wrench_.reset();
  acting_wrench_.reset();
  return {};
}

bool ControlLoop::hall_plausible(std::span<const double> hall_counts) const {
  return finite(hall_counts) && std::all_of(hall_counts.begin(), hall_counts.end(), [&](double value) {
           return std::abs(value) <= plausibility_.max_hall_counts;
         });
}

Rejection ControlLoop::check_estimate(const Pose& estimate, const Pose& prediction) const {
  if (!finite(estimate)) return Rejection::kNotFinite;
  if (!inside(estimate[0], plausibility_.x_range_mm) || !inside(estimate[1], plausibility_.y_range_mm) ||
      !inside(estimate[2], plausibility_.z_range_mm))
    return Rejection::kWorkspace;
  // Compare on the 90-degree symmetry branch of the prediction, as the filter does.
  const Pose aligned = align_yaw_branch(estimate, prediction[5]);
  if (std::abs(aligned[3]) > plausibility_.max_tilt_deg || std::abs(aligned[4]) > plausibility_.max_tilt_deg)
    return Rejection::kTilt;
  for (std::size_t i = 0; i < 6; ++i) {
    const double difference = i < 3 ? aligned[i] - prediction[i] : wrap_deg(aligned[i] - prediction[i]);
    if (std::abs(difference) > plausibility_.max_innovation[i]) return Rejection::kInnovation;
  }
  return Rejection::kNone;
}

Status ControlLoop::stop(Status reason, std::span<double> command) {
  if (stopped_.ok()) stopped_ = reason;
  std::fill(command.begin(), command.end(), 0.0);
  return stopped_;
}

Status ControlLoop::step(std::span<const double> hall_counts, std::span<const double> coil_currents_abc,
                         const Pose& reference_mmdeg, std::span<double> command, CycleResult& result) {
  result = {};
  if (!initialized()) {
    std::fill(command.begin(), command.end(), 0.0);
    return {StatusCode::kNotInitialized, "ControlLoop::init was not called"};
  }
  if (hall_counts.size() != compensated_.size())
    return stop({StatusCode::kInvalidArgument, "Hall data size differs from init"}, command);
  if (!stopped_.ok()) return stop(stopped_, command);

  const Pose prediction = motion_filter_->predict(acting_wrench_);
  result.estimated_pose = prediction;  // replaced by the estimate when there is one
  // The Hall data are checked first, so the stages never compute with broken input.
  Rejection& rejection = result.rejection;
  if (!hall_plausible(hall_counts)) rejection = Rejection::kHallData;
  if (rejection == Rejection::kNone && !compensation_->compensate(hall_counts, coil_currents_abc, compensated_).ok())
    rejection = Rejection::kCompensation;
  if (rejection == Rejection::kNone &&
      !estimator_->estimate(compensated_, pose_, prediction, result.estimated_pose).ok())
    rejection = Rejection::kEstimator;
  if (rejection == Rejection::kNone) rejection = check_estimate(result.estimated_pose, prediction);
  const bool accepted = result.rejection == Rejection::kNone;
  rejected_cycles_ = accepted ? 0 : rejected_cycles_ + 1;
  result.rejected_cycles = rejected_cycles_;
  if (rejected_cycles_ >= plausibility_.max_rejected_cycles)
    return stop({StatusCode::kEstimatorLost, "too many rejected estimates in a row"}, command);

  const MotionEstimate motion =
      motion_filter_->update(accepted ? std::optional<Pose>(result.estimated_pose) : std::nullopt);
  pose_ = motion.pose;
  result.filtered_pose = motion.pose;
  result.velocity = motion.velocity;
  result.wrench = controller_->compute(motion.pose, motion.velocity, reference_mmdeg, achieved_wrench_);
  if (!finite(result.wrench)) return stop({StatusCode::kNumericalFailure, "controller wrench is not finite"}, command);
  const Status actuated = actuation_->compute(result.wrench, motion.pose, command, result.achieved_wrench);
  if (!actuated.ok()) return stop(actuated, command);
  acting_wrench_ = achieved_wrench_;
  achieved_wrench_ = result.achieved_wrench;
  return {};
}

}  // namespace maglevcontrol
