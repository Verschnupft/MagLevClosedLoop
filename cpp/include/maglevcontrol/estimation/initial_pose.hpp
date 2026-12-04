#pragma once

#include <span>

#include "maglevcontrol/interfaces.hpp"
#include "maglevcontrol/plant.hpp"

namespace maglevcontrol {

// Start pose without a prior, for the host before the loop starts (coils off): a single-frame estimator that needs no
// start value (the log MLP) on `frames` Hall frames, averaged. The first window is around the field-weighted centroid
// of the sensors and is refined once with the first estimate, so it works for any M x N grid. Yaw: the branch in
// [0, 90) deg (90-degree mover symmetry). The estimator is not owned and must outlive this object.
class InitialPoseEstimator : public Checked {
 public:
  InitialPoseEstimator(const PlantModel& plant, PoseEstimator& estimator, int frames);
  void reset() { count_ = 0; }
  // Adds one frame; `done` once `frames` frames are in.
  Status add(std::span<const double> hall_counts, bool& done);
  // Mean of the frames so far.
  Pose pose_mmdeg() const;

 private:
  Pose centroid_mmdeg(std::span<const double> hall_counts) const;

  const PlantModel& plant_;
  PoseEstimator& estimator_;
  int frames_;
  int count_ = 0;
  Pose first_{};  // window and yaw branch of the later frames
  Pose sum_{};
};

}  // namespace maglevcontrol
