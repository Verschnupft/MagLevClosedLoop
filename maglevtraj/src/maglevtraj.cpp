#include "../include/maglevtraj.h"

#include <cstdio>
#include <memory>
#include <string>

#include "program.hpp"

using namespace mlt;

struct MltHandle {
    Program program;
};

extern "C" {

MLT_API MltHandle* mlt_create(const char* config_path, char* err, int err_len)
{
    return mlt_create_with(config_path, nullptr, err, err_len);
}

MLT_API MltHandle* mlt_create_with(const char* config_path, const char* overrides, char* err, int err_len)
{
    std::unique_ptr<MltHandle> t(new MltHandle());
    std::string e;
    Config c;
    if (!config_path || !c.load(config_path)) e = std::string("cannot read config file ") + (config_path ? config_path : "");
    else {
        if (overrides) c.parse(overrides);
        t->program.configure(c, e);
    }
    if (!e.empty()) {
        if (err && err_len > 0) std::snprintf(err, (size_t)err_len, "%s", e.c_str());
        return nullptr;
    }
    return t.release();
}

MLT_API void mlt_destroy(MltHandle* t) { delete t; }

MLT_API int mlt_start(MltHandle* t, const float* pose)
{
    if (!t || !pose) return -1;
    double p[6];
    for (int i = 0; i < 6; ++i) p[i] = pose[i];
    t->program.start(p);
    return 0;
}

MLT_API int mlt_step(MltHandle* t, double dt_s, float* pose, float* vel, float* acc)
{
    if (!t || !pose || !vel || !acc || !t->program.started()) return -1;
    const Program::State s = t->program.step(dt_s);
    const MotionProfile& m = t->program.motion();
    for (int i = 0; i < 6; ++i) {
        pose[i] = (float)m.pose()[i];
        vel[i] = (float)m.velocity()[i];
        acc[i] = (float)m.acceleration()[i];
    }
    return (int)s;
}

MLT_API int mlt_move_to(MltHandle* t, const float* target)
{
    if (!t || !target) return -1;
    double p[6];
    for (int i = 0; i < 6; ++i) p[i] = target[i];
    return t->program.move_to(p) ? 0 : -1;
}

}  // extern "C"
