#pragma once

#include "maglevcontrol/config.hpp"
#include "maglevcontrol/interfaces.hpp"

namespace maglevcontrol {

// Per-axis cascade: position P loop plus reference velocity (feed-forward) -> desired velocity -> velocity PID loop
// -> wrench.
// Ported from MagLevWhiteBox (`MimoController` of `SisoController`): forward-Euler integral, backward-Euler
// derivative on the measurement with a first-order filter, anti-windup by back-calculation with k_aw = ki / kp
// (tracking time = integral time). Units follow the pose: mm, deg, s.
class CascadedPidController final : public Controller {
 public:
  CascadedPidController(const CascadedPidConfig& config, double dt_s);
  void reset() override;
  Wrench compute(const Pose& pose_mmdeg, const Axes& velocity, const Pose& reference_mmdeg,
                 const Axes& reference_velocity, const std::optional<Wrench>& achieved_wrench) override;

 private:
  CascadedPidConfig config_;
  double dt_s_;
  Axes kaw_{};
  Axes previous_velocity_{};
  Axes previous_error_{};
  Axes integral_{};
  Axes derivative_{};
  std::optional<Wrench> previous_wrench_;
};

}  // namespace maglevcontrol
