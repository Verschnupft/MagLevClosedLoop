#include "maglevcontrol/control_loop.hpp"

#include <stdexcept>

namespace maglevcontrol {

void ControlLoop::init(CoilFieldCompensation& compensation, PoseEstimator& estimator, MotionFilter& motion_filter,
                       Controller& controller, Actuation& actuation, std::size_t hall_value_count,
                       const Pose& initial_pose_mmdeg) {
  if (hall_value_count == 0 || hall_value_count % kHallValuesPerTile != 0)
    throw std::invalid_argument("Hall data must hold 150 values per tile");
  compensation_ = &compensation;
  estimator_ = &estimator;
  motion_filter_ = &motion_filter;
  controller_ = &controller;
  actuation_ = &actuation;
  compensated_.assign(hall_value_count, 0.0);
  reset(initial_pose_mmdeg);
}

void ControlLoop::reset(const Pose& initial_pose_mmdeg) {
  if (!initialized()) throw std::logic_error("ControlLoop::init was not called");
  motion_filter_->reset(initial_pose_mmdeg);
  controller_->reset();
  pose_ = initial_pose_mmdeg;
  achieved_wrench_.reset();
  acting_wrench_.reset();
}

CycleResult ControlLoop::step(std::span<const double> hall_counts, std::span<const double> coil_currents_abc,
                              const Pose& reference_mmdeg, const Axes& reference_velocity,
                              std::span<double> command) {
  if (!initialized()) throw std::logic_error("ControlLoop::init was not called");
  if (hall_counts.size() != compensated_.size()) throw std::invalid_argument("Hall data size differs from init");
  compensation_->compensate(hall_counts, coil_currents_abc, compensated_);
  CycleResult result{};
  const Pose prediction = motion_filter_->predict(acting_wrench_);
  result.estimated_pose = estimator_->estimate(compensated_, pose_, prediction);
  const MotionEstimate motion = motion_filter_->update(result.estimated_pose);
  pose_ = motion.pose;
  result.filtered_pose = motion.pose;
  result.velocity = motion.velocity;
  result.wrench =
      controller_->compute(motion.pose, motion.velocity, reference_mmdeg, reference_velocity, achieved_wrench_);
  result.achieved_wrench = actuation_->compute(result.wrench, motion.pose, command);
  acting_wrench_ = achieved_wrench_;
  achieved_wrench_ = result.achieved_wrench;
  return result;
}

}  // namespace maglevcontrol
