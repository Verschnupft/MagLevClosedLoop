#include "maglevcontrol/reference/scheduled_motion.hpp"

#include <algorithm>
#include <limits>

namespace maglevcontrol {

ScheduledMotionProfile::ScheduledMotionProfile(const MotionLimits& limits, const Pose& initial_pose_mmdeg,
                                               std::vector<std::pair<double, Pose>> targets) {
  std::stable_sort(targets.begin(), targets.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  TrapezoidalMotionProfile profile(limits, initial_pose_mmdeg);
  require(profile.status());
  start_times_s_.push_back(-std::numeric_limits<double>::infinity());
  profiles_.push_back(profile);
  for (const auto& [time_s, target] : targets) {
    profile.move_to(target, time_s);
    start_times_s_.push_back(time_s);
    profiles_.push_back(profile);
  }
}

const TrapezoidalMotionProfile& ScheduledMotionProfile::active(double time_s) const {
  const auto started = std::upper_bound(start_times_s_.begin(), start_times_s_.end(), time_s) - start_times_s_.begin();
  return profiles_[static_cast<std::size_t>(std::max<std::ptrdiff_t>(started - 1, 0))];
}

bool ScheduledMotionProfile::done(double time_s) const {
  return time_s >= start_times_s_.back() && profiles_.back().done(time_s);
}

Pose ScheduledMotionProfile::pose_mmdeg(double time_s) const { return active(time_s).pose_mmdeg(time_s); }

}  // namespace maglevcontrol
