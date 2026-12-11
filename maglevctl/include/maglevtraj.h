/* maglevtraj -- trajectory planner for the MagLev mover: reference pose, velocity and acceleration per cycle, from a
 * program file of targets (jerk-limited moves on straight lines). Part of libmaglevctl.so (src/trajectory/), but
 * independent of the controller: the host gives its output to the controller (mlc_set_reference).
 *
 *     MltHandle* t = mlt_create("configs/trajectory/beckhoff_default.ini", err, sizeof err);   // not real-time
 *     once the controller is ready (mlc_state == MLC_STATE_READY):  mlt_start(t, info.pos);
 *     every cycle:  state = mlt_step(t, 0.00025, pose, vel, acc);
 *                   mlc_set_reference(h, state == MLT_LANDED ? NULL : pose, vel, acc);
 *     mlt_destroy(t);                                                               // not real-time
 *
 * Config: [motion] max_velocity, max_acceleration, max_jerk (6 values each: x, y, z in mm, roll, pitch, yaw in deg;
 * per s, s^2, s^3; x and y: limit of the planar magnitude, with the x values); default: the Beckhoff TF5430 default
 * dynamics, yaw 90 / 180 / 900. [program] file (optional, relative to the config): one target per line,
 * "x y z roll pitch yaw hold_s"; x, y relative to the centre of the 240 mm tile the mover starts on; z = 0: the start
 * height (rest height); hold_s: wait after the move; '#' comments. A last target with z = 0 lands.
 * Poses: mm and deg, the frame of the caller (maglevctl: info frame). mlt_step does no allocation and no file I/O.
 */
#ifndef MAGLEVTRAJ_H
#define MAGLEVTRAJ_H

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define MLT_API __declspec(dllexport)
#else
#define MLT_API __attribute__((visibility("default")))
#endif

#define MLT_AT_REST 0    /* no move runs: the program has ended (or there is none); the last target is held */
#define MLT_MOVING 1     /* a move or a hold of the program runs */
#define MLT_LANDED 2     /* the program has landed: switch the controller off */

typedef struct MltHandle MltHandle;

/* NULL on error (message in err). */
MLT_API MltHandle* mlt_create(const char* config_path, char* err, int err_len);
/* The same with overrides: config text read after the file, e.g. "[program]\nfile = t1.txt\n". */
MLT_API MltHandle* mlt_create_with(const char* config_path, const char* overrides, char* err, int err_len);
MLT_API void mlt_destroy(MltHandle* t);

/* Starts at pose (the mover at rest, e.g. the estimate when the controller has taken over) and runs the program. */
MLT_API int mlt_start(MltHandle* t, const float* pose);
/* Advances by dt_s; writes the reference pose, velocity, acceleration (6 values each). MLT_*, or -1 before mlt_start. */
MLT_API int mlt_step(MltHandle* t, double dt_s, float* pose, float* vel, float* acc);
/* One move to target (absolute pose) without the program. 0 = ok, -1 = a move or the program still runs. */
MLT_API int mlt_move_to(MltHandle* t, const float* target);

#ifdef __cplusplus
}
#endif
#endif
