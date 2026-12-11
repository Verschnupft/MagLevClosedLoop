// Builds the stages named in the config. Keys and defaults:
//   [compensation] name = stator_cascade | none
//   [estimator]    name = template | network | gauss_newton   (default template; the others need [filter] name)
//   [sensors]      name = tile_window | nearest   (default tile_window; not for the template; nearest: count, default 24)
//   [filter]       name = low_pass | kalman       (not with the template, which has its own filter)
//   [sequence]     name = lift_off | passive | external   (passive: no current; external: mlc_set_reference)
//   [controller]   name = pid | imc               (gains in [control])
//   [feedforward]  name = none | acceleration     (default none)
//   [actuation]    name = halbach_dq
#pragma once

#include <memory>

#include "core/stages.hpp"

namespace mlc {

struct Stages {
    std::unique_ptr<Compensation> compensation;
    std::unique_ptr<PoseEstimation> pose;
    std::unique_ptr<Sequence> sequence;
    std::unique_ptr<Controller> controller;
    std::unique_ptr<Feedforward> feedforward;
    std::unique_ptr<Actuation> actuation;
};

// Not real-time. False with a message in err if a name is unknown or a stage cannot be configured.
bool make_stages(const Config& c, const Grid& g, const MoverParams& mp, Stages& s, std::string& err);

}  // namespace mlc
