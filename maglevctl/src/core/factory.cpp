#include "core/factory.hpp"

#include "stages/control/controller.hpp"
#include "stages/control/feedforward.hpp"
#include "stages/estimation/modular/modular_pose.hpp"
#include "stages/estimation/modular/estimator/gauss_newton_pose.hpp"
#include "stages/estimation/modular/estimator/network_pose.hpp"
#include "stages/compensation/no_compensation.hpp"
#include "stages/estimation/modular/filter/pose_filters.hpp"
#include "stages/estimation/modular/selection/sensor_selection.hpp"
#include "stages/compensation/stator_compensation.hpp"
#include "stages/estimation/closed/template_pose.hpp"
#include "stages/actuation/wrench_to_currents.hpp"

namespace mlc {

static std::string unknown(const std::string& section, const std::string& name)
{
    return "unknown " + section + ".name " + name;
}

static bool make_sensors(const Config& c, const Grid& g, std::unique_ptr<SensorSelection>& s, std::string& err)
{
    const std::string name = c.str("sensors.name", "tile_window");
    if (name == "tile_window") s.reset(new TileWindowSelection());
    else if (name == "nearest") s.reset(new NearestSelection());
    else { err = unknown("sensors", name); return false; }
    return s->configure(c, g, err);
}

// After the controller: the filter is designed for its velocity-loop bandwidth.
static bool make_pose(const Config& c, const Grid& g, const MoverParams& mp, Stages& s, std::string& err)
{
    const std::string name = c.str("estimator.name", "template");
    const std::string filter_name = c.str("filter.name", "");
    if (name == "template") {
        if (!filter_name.empty()) { err = "the template estimator has its own filter: remove [filter]"; return false; }
        if (!c.str("sensors.name", "").empty()) { err = "the template estimator selects its own sensors: remove [sensors]"; return false; }
        s.pose.reset(new TemplatePoseEstimation());
        return s.pose->configure(c, g, err);
    }
    std::unique_ptr<SensorSelection> sensors;
    if (!make_sensors(c, g, sensors, err)) return false;
    std::unique_ptr<PoseEstimator> estimator;
    if (name == "network") estimator.reset(new NetworkPoseEstimator(std::move(sensors)));
    else if (name == "gauss_newton") estimator.reset(new GaussNewtonPoseEstimator(std::move(sensors)));
    else { err = unknown("estimator", name); return false; }
    if (!estimator->configure(c, g, err)) return false;
    std::unique_ptr<PoseFilter> filter;
    if (filter_name == "low_pass") filter.reset(new LowPassFilter());
    else if (filter_name == "kalman") filter.reset(new KalmanFilter());
    else { err = filter_name.empty() ? "estimator " + name + " needs [filter] name" : unknown("filter", filter_name); return false; }
    double bandwidth[6];
    s.controller->velocity_bandwidth(bandwidth);
    if (!filter->configure(c, mp, bandwidth, err)) return false;
    s.pose.reset(new ModularPoseEstimation(std::move(estimator), std::move(filter)));
    return s.pose->configure(c, g, err);
}

bool make_stages(const Config& c, const Grid& g, const MoverParams& mp, Stages& s, std::string& err)
{
    std::string name = c.str("compensation.name", "stator_cascade");
    if (name == "stator_cascade") s.compensation.reset(new StatorCascadeCompensation());
    else if (name == "none") s.compensation.reset(new NoCompensation());
    else { err = unknown("compensation", name); return false; }
    if (!s.compensation->configure(c, g, err)) return false;

    name = c.str("controller.name", "pid");
    if (name == "pid") s.controller.reset(new PidController());
    else if (name == "imc") s.controller.reset(new ImcController());
    else { err = unknown("controller", name); return false; }
    if (!s.controller->configure(c, mp, err)) return false;

    if (!make_pose(c, g, mp, s, err)) return false;

    name = c.str("feedforward.name", "none");
    if (name == "none") s.feedforward.reset(new NoFeedforward());
    else if (name == "acceleration") s.feedforward.reset(new AccelerationFeedforward());
    else { err = unknown("feedforward", name); return false; }
    if (!s.feedforward->configure(c, mp, err)) return false;

    name = c.str("actuation.name", "halbach_dq");
    if (name == "halbach_dq") s.actuation.reset(new HalbachDqActuation());
    else { err = unknown("actuation", name); return false; }
    return s.actuation->configure(c, g, err);
}

}  // namespace mlc
