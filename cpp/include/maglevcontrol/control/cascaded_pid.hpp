#pragma once

#include "maglevcontrol/config.hpp"
#include "maglevcontrol/interfaces.hpp"

namespace maglevcontrol {

// Per-axis cascade: position P loop -> desired velocity -> velocity PI loop -> wrench.
// Ported from MagLevWhiteBox (`MimoController` of `SisoController`) without its D part (IMC gives kd = 0):
// forward-Euler integral, anti-windup by back-calculation with k_aw = ki / kp (tracking time = integral time).
// Units follow the pose: mm, deg, s.
class CascadedPidController final : public Controller {
 public:
  CascadedPidController(const CascadedPidConfig& config, double dt_s);
  void reset() override;
  Wrench compute(const Pose& pose_mmdeg, const Axes& velocity, const Pose& reference_mmdeg,
                 const std::optional<Wrench>& achieved_wrench) override;

 private:
  CascadedPidConfig config_;
  double dt_s_;
  Axes kaw_{};
  Axes previous_error_{};
  Axes integral_{};
  std::optional<Wrench> previous_wrench_;
};

}  // namespace maglevcontrol
