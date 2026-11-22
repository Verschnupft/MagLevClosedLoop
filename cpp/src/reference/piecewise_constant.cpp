#include "maglevcontrol/reference/piecewise_constant.hpp"

#include <algorithm>
#include <stdexcept>

namespace maglevcontrol {

PiecewiseConstantReference::PiecewiseConstantReference(std::vector<std::pair<double, Pose>> schedule) {
  if (schedule.empty()) throw std::invalid_argument("reference schedule is empty");
  std::stable_sort(schedule.begin(), schedule.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  for (const auto& [time_s, pose] : schedule) {
    times_s_.push_back(time_s);
    poses_.push_back(pose);
  }
}

Pose PiecewiseConstantReference::pose_mmdeg(double time_s) const {
  const auto started = std::upper_bound(times_s_.begin(), times_s_.end(), time_s) - times_s_.begin();
  return poses_[static_cast<std::size_t>(std::max<std::ptrdiff_t>(started - 1, 0))];
}

}  // namespace maglevcontrol
