#include "stages/estimation/modular/selection/sensor_selection.hpp"

#include <algorithm>

#include "third_party/nc/single_tile_sensors.h"

namespace mlc {

bool NearestSelection::configure(const Config& c, const Grid& g, std::string& err)
{
    const int n = g.tiles() * (int)GK_N_SENSORS;
    count_ = (int)c.num("sensors.count", 24.f);
    if (count_ < 1 || count_ > n) { err = "sensors.count must be 1.." + std::to_string(n); return false; }
    xy_.resize(2 * n);
    for (int t = 0; t < g.tiles(); ++t) {
        const double cx = ((t % g.cols) + 0.5) * TILE_MM, cy = (g.rows - t / g.cols - 0.5) * TILE_MM;
        for (int s = 0; s < (int)GK_N_SENSORS; ++s) {
            xy_[2 * (t * GK_N_SENSORS + s)] = cx + GK_SENSOR_XY[2 * s] * 1000.0;
            xy_[2 * (t * GK_N_SENSORS + s) + 1] = cy + GK_SENSOR_XY[2 * s + 1] * 1000.0;
        }
    }
    dist_.resize(n);
    return true;
}

void NearestSelection::select(double x_mm, double y_mm, int* index, double* offset_mm)
{
    for (int i = 0; i < (int)dist_.size(); ++i) {
        const double dx = xy_[2 * i] - x_mm, dy = xy_[2 * i + 1] - y_mm;
        dist_[i] = {dx * dx + dy * dy, i};
    }
    std::nth_element(dist_.begin(), dist_.begin() + (count_ - 1), dist_.end());
    std::sort(dist_.begin(), dist_.begin() + count_);
    for (int i = 0; i < count_; ++i) index[i] = dist_[i].second;
    offset_mm[0] = x_mm - 0.5 * TILE_MM;
    offset_mm[1] = y_mm - 0.5 * TILE_MM;
}

}  // namespace mlc
