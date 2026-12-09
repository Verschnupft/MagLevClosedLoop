// Gauss-Newton pose fit: the APM4330 magnet model (20 cuboid magnets) fitted to the Hall values of the sensors nearest
// the mover (any tile of the array), CPU.
// Continues from its own last pose ("track") every cycle; a fit that moves too far or fits badly is rejected and the
// pose is held. Real-time: no allocation, fixed loop counts.
#pragma once

#include <vector>

namespace mlc {

class GaussNewton {
public:
    GaussNewton();
    // Sensor positions of a rows x cols tile array (not real-time).
    void configure(int rows, int cols);
    // One fit, hall = 150 values per tile. Tracking: starts from the track (p0 / R0 unused). Not tracking: starts
    // from p0 / R0 (m, array centre = 0, bottom-face centre; R mover -> world, row-major). Result in p / R (the start
    // pose if rejected).
    // Returns true if accepted.
    bool fit(const float* hall, const float* p0, const float* R0, float* p, float* R);
    bool tracking() const { return tracking_; }
    void reset() { tracking_ = false; n_rejected_ = 0; }

private:
    float mag_[20 * 8];
    std::vector<float> sensor_xy_;   // x, y per sensor of the array, m
    bool tracking_ = false;
    unsigned n_rejected_ = 0;
    float track_p_[3] = {}, track_R_[9] = {};
};

}  // namespace mlc
