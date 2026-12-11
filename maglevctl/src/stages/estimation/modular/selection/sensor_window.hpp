// The 50-sensor window (one tile's sensor layout) whose centre is nearest a position, on any rows x cols tile array.
// The sensor lattice repeats under shifts (24 a, 24 b) mm with a + b even, so every such window has the single-tile
// layout the pose networks and the Gauss-Newton fit were made for. Port of MagLevClosedLoop `SensorWindow`
// (MagLevPoseEstimation `util/sensor_window.py`).
#pragma once

#include <string>
#include <vector>

namespace mlc {

class SensorWindow {
public:
    static const int N = 50;
    // Not real-time. False if the sensor layout does not repeat across the tiles.
    bool configure(int rows, int cols, std::string& err);
    // Window nearest (x_mm, y_mm) (info frame: mm from the bottom-left array corner). offset_mm: shift of the window
    // against the bottom-left tile (its centre is at offset + 120 mm); index: flat sensor indices (tile * 50 + sensor)
    // in single-tile sensor order.
    void select(double x_mm, double y_mm, double* offset_mm, int* index) const;

private:
    int shifts_x_ = 0, shifts_y_ = 0;
    std::vector<int> index_;   // N per shift (a, b), row-major in b
};

}  // namespace mlc
