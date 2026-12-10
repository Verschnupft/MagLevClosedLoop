// Builds the stages named in the config. Keys and defaults:
//   [compensation] name = stator_cascade | none
//   [estimator]    name = template | network      (default template; network needs [filter] name)
//   [sensors]      name = tile_window | nearest   (default tile_window; for the network; nearest: count, default 24)
//   [filter]       name = low_pass | kalman       (not with the template, which has its own filter)
//   [sequence]     name = lift_off | passive      (passive: no current, the pose is still estimated)
//   [controller]   name = pid                     (gains in [control])
//   [actuation]    name = halbach_dq
#pragma once

#include <memory>

#include "stages.hpp"

namespace mlc {

struct Stages {
    std::unique_ptr<Compensation> compensation;
    std::unique_ptr<PoseEstimation> pose;
    std::unique_ptr<Sequence> sequence;
    std::unique_ptr<Controller> controller;
    std::unique_ptr<Actuation> actuation;
};

// Not real-time. False with a message in err if a name is unknown or a stage cannot be configured.
bool make_stages(const Config& c, const Grid& g, const MoverParams& mp, Stages& s, std::string& err);

}  // namespace mlc
