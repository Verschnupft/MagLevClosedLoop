/* maglevctl -- controller for the APM4330 mover on one tile or an array of rows x cols tiles (each: 24 coil units,
 * 50 three-axis Hall sensors), called by the TwinCAT module once per 4 kHz cycle with its data areas.
 *
 *     char err[512];
 *     MlcHandle* h = mlc_create("configs/apm4330.ini", err, sizeof err);    // not real-time
 *     n = mlc_tiles(h);  MlcTcInput / MlcTcOutput point to arrays sized for n tiles (see below)
 *     every cycle:  copy the input data area to `in`;  mlc_cycle(h, &in, &out, &info);  send `out`
 *                   (keep the arrays of `out`: they are also an input)
 *     mlc_destroy(h);                                                       // not real-time
 *
 * One cycle: overheat check -> CoE state machine -> stator-field compensation -> pose (Gauss-Newton fit, started by
 * the pose network if one is configured) -> PID -> wrench -> coil currents (src/wrench_to_currents.cpp) -> d / q /
 * phi with slew limit, coil cap and power limit -> alphabeta.
 *
 * mlc_cycle does no allocation, no file I/O and no locking. Positions: mm from the array's bottom-left corner (one
 * tile: (120, 120) = tile centre), the mover's bottom-face centre. Angles: deg, R = Rz(yaw) Ry(pitch) Rx(roll).
 * Hall: chip order [By, Bx, Bz] per sensor, sensor-major within a tile.
 */
#ifndef MAGLEVCTL_H
#define MAGLEVCTL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define MLC_API __declspec(dllexport)
#else
#define MLC_API __attribute__((visibility("default")))
#endif

#define MLC_VERSION "3.2.0"

typedef struct MlcHandle MlcHandle;

/* Per-tile arrays: tile t = row * cols + col (rows / cols from the config, [tiles]); row 0 = the top row (largest y),
 * col 0 = the left column (smallest x). Each array holds (count per tile) x (rows * cols) values, tile after tile. */
#define MLC_HALL_PER_TILE 150             /* 50 sensors x [By, Bx, Bz] */
#define MLC_UNITS_PER_TILE 24             /* coil units */
#define MLC_TEMPS_PER_TILE 6

/* the TwinCAT module's input data area */
typedef struct MlcTcInput {
    const int16_t* hall_sens;                    /* 150 per tile: raw Hall increments */
    const int32_t* temps;                        /* 6 per tile: drive temperatures */
    const int32_t* statusflag;                   /* 1 per tile: CoE status word (4135 = operation enabled) */
    const float* psu_input_time_to_shutdown_ms;  /* 1 per tile: PSU "input time to shutdown" (sets the power limit) */
} MlcTcInput;

/* the TwinCAT module's output data area. In: the command sent last cycle (applied now). Out: the new command. */
typedef struct MlcTcOutput {
    int16_t* d;                           /* 24 per tile: current magnitude, increments (575.44 per A) */
    int16_t* q;                           /* 24 per tile: bit 0 = enable */
    uint16_t* phi;                        /* 24 per tile: electrical angle, 65536 = 2 pi */
    int32_t* alphabeta;                   /* 48 per tile: [alpha_0, beta_0, alpha_1, ...], increments */
    int32_t* controlword;                 /* 1 per tile: CoE controlword */
} MlcTcOutput;

/* the TwinCAT module's info data area */
typedef struct MlcTcInfo {
    float pos[6];                         /* pose estimate: x, y, z (mm), roll, pitch, yaw (deg) */
    float setpos[6];                      /* reference, same units */
    uint64_t m_counter;                   /* cycle counter (reset by overheat / the CoE state machine) */
} MlcTcInfo;

/* Reads the config file and loads the pose network (TensorRT: builds the engine once, takes up to a minute).
 * NULL on error (message in err). */
MLC_API MlcHandle* mlc_create(const char* config_path, char* err, int err_len);
/* The same with overrides: config text read after the file, e.g. "[compensation]\nname = none\n" (simulation). */
MLC_API MlcHandle* mlc_create_with(const char* config_path, const char* overrides, char* err, int err_len);
MLC_API void mlc_destroy(MlcHandle* h);

/* Number of tiles (rows * cols): the per-tile arrays of MlcTcInput / MlcTcOutput must be sized for it. */
MLC_API int mlc_tiles(MlcHandle* h);

/* One cycle. 0 = ok, < 0 = error (mlc_last_error); `out` then holds zero current. */
MLC_API int mlc_cycle(MlcHandle* h, const MlcTcInput* in, MlcTcOutput* out, MlcTcInfo* info);

/* Runs the configured pose network once (150 Hall values of one tile -> 8 outputs, tile-centred).
 * Returns 8, or < 0 (no network / error). */
MLC_API int mlc_network_infer(MlcHandle* h, const float* in150, float* out8);

MLC_API const char* mlc_last_error(MlcHandle* h);

/* 1 if a finite sequence ([sequence] name = program) has ended, else 0. */
MLC_API int mlc_sequence_done(MlcHandle* h);

/* Motion profile alone (the trajectory planner of [sequence] name = program), e.g. for a reference in the TwinCAT
 * module: straight line from rest to rest with a jerk-limited velocity profile, all axes together. Poses and limits:
 * 6 values (x, y, z in mm, roll, pitch, yaw in deg; limits per s, s^2, s^3, > 0; x and y: planar magnitude, with the
 * x limits). create / destroy are not real-time. */
typedef struct MlcMotion MlcMotion;
MLC_API MlcMotion* mlc_motion_create(const double* max_velocity, const double* max_acceleration, const double* max_jerk,
                                     const double* pose, char* err, int err_len);
MLC_API void mlc_motion_destroy(MlcMotion* m);
/* Starts a move to target. 0 = ok, -1 = a move still runs (it goes on). */
MLC_API int mlc_motion_move_to(MlcMotion* m, const double* target);
/* Advances by dt_s and writes the reference pose, velocity and acceleration. 1 = moving, 0 = at rest, -1 = error. */
MLC_API int mlc_motion_step(MlcMotion* m, double dt_s, double* pose, double* velocity, double* acceleration);

#ifdef __cplusplus
}
#endif
#endif
