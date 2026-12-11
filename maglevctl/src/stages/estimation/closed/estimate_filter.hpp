// The template's EMA velocity filter: pose of a cycle -> Estimate with filtered velocities.
#pragma once
#include "core/stages.hpp"

namespace mlc {

// Pose -> filtered velocities. Every cycle, also before lift-off.
class EstimateFilter {
public:
    void configure(float dt, float alpha) { dt_ = dt; alpha_ = alpha; }
    void reset() { init_ = false; }
    void update(const float* p, const float* R, Estimate& e);

private:
    float dt_ = 0.00025f, alpha_ = 0.1f;
    bool init_ = false;
};

}  // namespace mlc
