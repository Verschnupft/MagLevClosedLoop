#include "stages/estimation/modular/selection/sensor_window.hpp"

#include <cmath>
#include <map>
#include <utility>

#include "third_party/nc/single_tile_sensors.h"

namespace mlc {

static const double PITCH_MM = 24.0;        // lattice pitch
static const double KEY_PITCH_MM = 12.0;    // half the pitch: every sensor lies on this grid
static const double CENTRE_MM = 120.0;      // window centre in window coordinates
static const int SHIFTS_PER_TILE = 10;      // 240 mm / 24 mm
static const double TILE_MM = 240.0;

typedef std::pair<long long, long long> Key;

static Key key(double x_mm, double y_mm) { return Key(std::llround(x_mm / KEY_PITCH_MM), std::llround(y_mm / KEY_PITCH_MM)); }

bool SensorWindow::configure(int rows, int cols, std::string& err)
{
    shifts_x_ = (cols - 1) * SHIFTS_PER_TILE;
    shifts_y_ = (rows - 1) * SHIFTS_PER_TILE;
    // sensor positions, info frame; the bottom-left tile (row rows - 1, col 0) defines the window order
    std::map<Key, int> index_of;
    Key base[N];
    for (int t = 0; t < rows * cols; ++t) {
        const double cx = ((t % cols) + 0.5) * TILE_MM, cy = (rows - t / cols - 0.5) * TILE_MM;
        for (int s = 0; s < N; ++s) {
            const Key k = key(cx + GK_SENSOR_XY[2 * s] * 1000.0, cy + GK_SENSOR_XY[2 * s + 1] * 1000.0);
            index_of[k] = t * N + s;
            if (t == (rows - 1) * cols) base[s] = k;
        }
    }
    index_.assign((size_t)(shifts_x_ + 1) * (shifts_y_ + 1) * N, 0);
    for (int b = 0; b <= shifts_y_; ++b)
        for (int a = 0; a <= shifts_x_; ++a) {
            if ((a + b) % 2 == 1) continue;
            int* window = &index_[((size_t)b * (shifts_x_ + 1) + a) * N];
            for (int s = 0; s < N; ++s) {
                const auto it = index_of.find(Key(base[s].first + 2 * a, base[s].second + 2 * b));
                if (it == index_of.end()) { err = "sensor lattice does not repeat across tiles"; return false; }
                window[s] = it->second;
            }
        }
    return true;
}

void SensorWindow::select(double x_mm, double y_mm, double* offset_mm, int* index) const
{
    const double upper[2] = {(double)shifts_x_, (double)shifts_y_};
    const double target[2] = {(x_mm - CENTRE_MM) / PITCH_MM, (y_mm - CENTRE_MM) / PITCH_MM};
    const double base[2] = {std::floor(std::fmin(std::fmax(target[0], 0.0), upper[0])),
                            std::floor(std::fmin(std::fmax(target[1], 0.0), upper[1]))};
    static const int CORNERS[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
    double best_distance = 1e300;
    int best[2] = {0, 0};
    // distance to the unclipped target: at the array edge a tie would allow a window shifted inward, which puts the
    // position outside the training range
    for (const auto& c : CORNERS) {
        const int a = (int)std::fmin(base[0] + c[0], upper[0]);
        const int b = (int)std::fmin(base[1] + c[1], upper[1]);
        if ((a + b) % 2 == 1) continue;
        const double d = std::hypot(a - target[0], b - target[1]);
        if (d < best_distance) { best_distance = d; best[0] = a; best[1] = b; }
    }
    offset_mm[0] = best[0] * PITCH_MM;
    offset_mm[1] = best[1] * PITCH_MM;
    const int* window = &index_[((size_t)best[1] * (shifts_x_ + 1) + best[0]) * N];
    for (int s = 0; s < N; ++s) index[s] = window[s];
}

}  // namespace mlc
