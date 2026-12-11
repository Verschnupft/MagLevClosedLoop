// Sensor selections ([sensors] name). A network must get the selection it was trained on.
#pragma once

#include <utility>
#include <vector>

#include "stages/estimation/modular/selection/sensor_window.hpp"
#include "core/stages.hpp"

namespace mlc {

// [sensors] name = tile_window (default): the 50-sensor window with the single-tile layout whose centre is nearest the
// position (sensor_window.hpp), in single-tile order; the estimate is relative to the window centre.
class TileWindowSelection : public SensorSelection {
public:
    bool configure(const Config&, const Grid& g, std::string& err) override { return window_.configure(g.rows, g.cols, err); }
    const char* name() const override { return "tile_window"; }
    int count() const override { return SensorWindow::N; }
    void select(double x_mm, double y_mm, int* index, double* offset_mm) override { window_.select(x_mm, y_mm, offset_mm, index); }

private:
    SensorWindow window_;
};

// [sensors] name = nearest, count = N (default 24): the N sensors nearest the position, nearest first; the estimate is
// relative to the position.
class NearestSelection : public SensorSelection {
public:
    bool configure(const Config& c, const Grid& g, std::string& err) override;
    const char* name() const override { return "nearest"; }
    int count() const override { return count_; }
    void select(double x_mm, double y_mm, int* index, double* offset_mm) override;

private:
    int count_ = 24;
    std::vector<double> xy_;                    // sensor positions, info frame, mm
    std::vector<std::pair<double, int>> dist_;  // squared distance, index (preallocated)
};

}  // namespace mlc
