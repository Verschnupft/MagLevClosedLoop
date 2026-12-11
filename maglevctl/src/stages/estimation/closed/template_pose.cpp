#include "stages/estimation/closed/template_pose.hpp"

#include <cstring>

namespace mlc {

static const unsigned START_PERIOD = 4;   // without a track, a (re)start of the pose fit every 4th cycle
static const float EMA_ALPHA = 0.1f;      // EMA coefficient of the velocity filter per cycle (ControlParams)

bool TemplatePoseEstimation::configure(const Config& c, const Grid& g, std::string& err)
{
    g_ = g;
    const std::string file = c.path("network.file");
    if (!file.empty()) {
        if (!net_.load(file, c.str("network.backend", "tensorrt"), c.num("network.cuda_graph", 0.f) != 0.f, err)) {
            err = "network.file " + file + ": " + err;
            return false;
        }
        if (net_.in_size() != HALL_PER_TILE) { err = "network.file " + file + ": not 150 inputs"; return false; }
        have_net_ = true;
    }
    gn_.configure(g.rows, g.cols);
    efilt_.configure(DT, EMA_ALPHA);
    return true;
}

bool TemplatePoseEstimation::update(const float* hall, const double*, Estimate& est, std::string& err)
{
    float p[3], R[9];
    if (!estimate(hall, p, R, err)) return false;
    efilt_.update(p, R, est);
    return true;
}

// pose of this cycle (p in m, array frame); false on a network error
bool TemplatePoseEstimation::estimate(const float* hall, float* p, float* R, std::string& err)
{
    float p0[3] = {0.f, 0.f, 0.f}, R0[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (!gn_.tracking()) {
        // a start costs ~4 fit iterations (+ the network): at most every START_PERIOD cycles, the pose is held between
        if (start_wait_ > 0) {
            --start_wait_;
            std::memcpy(p, last_p_, sizeof last_p_);
            std::memcpy(R, last_R_, sizeof last_R_);
            return true;
        }
        start_wait_ = START_PERIOD - 1;
        // the tile with the strongest field: the mover is above it
        int tile = 0;
        float best = -1.f;
        for (int t = 0; t < g_.tiles(); ++t) {
            float e = 0.f;
            for (int i = 0; i < HALL_PER_TILE; ++i) e += hall[HALL_PER_TILE * t + i] * hall[HALL_PER_TILE * t + i];
            if (e > best) { best = e; tile = t; }
        }
        const float cx = ((float)(tile % g_.cols) + 0.5f - 0.5f * (float)g_.cols) * 0.24f;
        const float cy = (0.5f * (float)g_.rows - (float)(tile / g_.cols) - 0.5f) * 0.24f;
        if (have_net_) {   // start from the network's pose (the network sees that tile, tile-centred)
            if (!net_.infer(hall + HALL_PER_TILE * tile, p0, R0, err)) return false;
            p0[0] += cx; p0[1] += cy;
        } else if (have_pose_) {   // start from the last good pose
            std::memcpy(p0, last_p_, sizeof p0);
            std::memcpy(R0, last_R_, sizeof R0);
        } else {             // at first: the centre of that tile, resting
            p0[0] = cx; p0[1] = cy;
        }
    }
    if (gn_.fit(hall, p0, R0, p, R)) {   // accepted
        have_pose_ = true;
        std::memcpy(last_p_, p, sizeof last_p_);
        std::memcpy(last_R_, R, sizeof last_R_);
    }
    return true;
}

}  // namespace mlc
