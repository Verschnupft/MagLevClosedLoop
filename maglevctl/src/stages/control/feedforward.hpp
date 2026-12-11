// [feedforward] name = none (default) | acceleration: wrench added to the controller's. acceleration: mass x
// reference acceleration and R diag(I) R^T x reference angular acceleration (zero unless the sequence has them, e.g.
// external with the trajectory planner).
#pragma once

#include "core/stages.hpp"

namespace mlc {

class NoFeedforward : public Feedforward {
public:
    bool configure(const Config&, const MoverParams&, std::string&) override { return true; }
    void step(const Estimate&, const Reference&, float*) override {}
};

class AccelerationFeedforward : public Feedforward {
public:
    bool configure(const Config&, const MoverParams& mp, std::string&) override { mp_ = mp; return true; }
    void step(const Estimate& e, const Reference& r, float* W) override
    {
        float b[3];
        for (int i = 0; i < 3; ++i) W[i] += mp_.mass * r.acc[i];
        for (int k = 0; k < 3; ++k)
            b[k] = mp_.inertia[k] * (e.R[k] * r.alpha[0] + e.R[3 + k] * r.alpha[1] + e.R[6 + k] * r.alpha[2]);
        for (int i = 0; i < 3; ++i) W[3 + i] += e.R[3 * i] * b[0] + e.R[3 * i + 1] * b[1] + e.R[3 * i + 2] * b[2];
    }

private:
    MoverParams mp_;
};

}  // namespace mlc
