#include "maglevcontrol/estimation/initial_pose.hpp"

#include <cmath>

namespace maglevcontrol {

InitialPoseEstimator::InitialPoseEstimator(const PlantModel& plant, PoseEstimator& estimator, int frames)
    : plant_(plant), estimator_(estimator), frames_(frames) {
  require(plant.validate());
  require(estimator.status());
  require(frames >= 1, "initial pose needs at least one frame");
}

Pose InitialPoseEstimator::centroid_mmdeg(std::span<const double> hall_counts) const {
  const double half_x_mm = plant_.array_width_m() * 500.0, half_y_mm = plant_.array_height_m() * 500.0;
  double weight = 0.0, x = 0.0, y = 0.0;
  for (std::size_t s = 0; s < plant_.sensor_positions_m.size(); ++s) {
    const double* b = hall_counts.data() + 3 * s;
    const double magnitude = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    weight += magnitude;
    x += magnitude * (plant_.sensor_positions_m[s][0] * 1000.0 + half_x_mm);
    y += magnitude * (plant_.sensor_positions_m[s][1] * 1000.0 + half_y_mm);
  }
  if (!(weight > 0.0)) return {half_x_mm, half_y_mm, 0.0, 0.0, 0.0, 45.0};
  return {x / weight, y / weight, 0.0, 0.0, 0.0, 45.0};  // yaw 45: the decoder picks the branch in [0, 90]
}

Status InitialPoseEstimator::add(std::span<const double> hall_counts, bool& done) {
  done = false;
  if (!status_.ok()) return status_;
  if (hall_counts.size() != plant_.sensor_positions_m.size() * 3)
    return {StatusCode::kInvalidArgument, "Hall data size does not match the grid"};
  if (count_ == 0) {
    Pose guess = centroid_mmdeg(hall_counts);
    for (int pass = 0; pass < 2; ++pass) {  // the second pass uses the window around the first estimate
      if (const Status estimated = estimator_.estimate(hall_counts, guess, guess, first_); !estimated.ok())
        return estimated;
      guess = first_;
    }
    sum_ = {};
  }
  Pose pose{};
  if (const Status estimated = estimator_.estimate(hall_counts, first_, first_, pose); !estimated.ok()) return estimated;
  for (std::size_t i = 0; i < 6; ++i) sum_[i] += pose[i];
  done = ++count_ >= frames_;
  return {};
}

Pose InitialPoseEstimator::pose_mmdeg() const {
  Pose mean = first_;
  if (count_ > 0)
    for (std::size_t i = 0; i < 6; ++i) mean[i] = sum_[i] / count_;
  mean[5] -= 90.0 * std::floor(mean[5] / 90.0);
  return mean;
}

}  // namespace maglevcontrol
