/* maglevctl -- controller for the APM4330 mover on one tile or an array of rows x cols tiles (each: 24 coil units,
 * 50 three-axis Hall sensors), called by the TwinCAT module once per 4 kHz cycle with its data areas.
 *
 *     char err[512];
 *     MlcHandle* h = mlc_create("configs/apm4330.ini", err, sizeof err);    // not real-time
 *     n = mlc_tiles(h);  MlcTcInput / MlcTcOutput point to arrays sized for n tiles (see below)
 *     every cycle:  copy the input data area to `in`;  mlc_cycle(h, &in, &out, &info);  send `out`
 *                   (keep the arrays of `out`: they are also an input)
 *                   once mlc_state(h) == MLC_STATE_READY: mlc_set_reference(h, pose, vel, acc)
 *     mlc_destroy(h);                                                       // not real-time
 *
 * One cycle: overheat check -> CoE state machine -> stator-field compensation -> pose estimation -> start-up (rest,
 * settle, soft start) -> controller (+ feed-forward) -> wrench -> coil currents -> d / q / phi with slew limit, coil
 * cap and power limit -> alphabeta. The stages are chosen in the config (src/core/factory.hpp). The reference comes
 * from the host (e.g. the trajectory planner of this library, include/maglevtraj.h); without one the controller holds
 * the pose it took over at.
 *
 * mlc_cycle does no allocation, no file I/O and no locking (with mlc_log_start, a separate thread writes the log).
 * Positions: mm from the array's bottom-left corner (one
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

#define MLC_VERSION "4.0.0"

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

/* Logs every mlc_cycle from now on to a new file <dir>/<date>_<time>_<config>[_<trajectory program>].mlclog: times,
 * Hall values, estimate, reference, controller and coil command (reader: python/maglevlog). The header holds the
 * active stages and the text of the configs. trajectory_config: the planner's config the host uses (only noted in the
 * log), NULL or "" = none. Never overwrites a file; creates dir. mlc_destroy closes the file. Not real-time.
 * 0 = ok, -1 = error (message in err; the controller runs without log). */
MLC_API int mlc_log_start(MlcHandle* h, const char* dir, const char* trajectory_config, char* err, int err_len);

/* Reference from the host, used from the next mlc_cycle on: pose x, y, z (mm, info frame), roll, pitch, yaw (deg);
 * vel, acc: per s and s^2 (Euler angle rates), NULL = zero. Until the controller takes over (MLC_STATE_RAMP) the
 * reference follows the estimate; set it from MLC_STATE_READY on, starting at info.pos. pose NULL: the controller
 * switches off (the mover has landed) until the drives are enabled again. 0 = ok; -1 = a value is not finite (the
 * reference stays). */
MLC_API int mlc_set_reference(MlcHandle* h, const float* pose, const float* vel, const float* acc);

/* State after the last mlc_cycle. */
#define MLC_STATE_DISABLED 0   /* drives not enabled (CoE start-up), zero current */
#define MLC_STATE_SETTLING 1   /* rest and settle (4500 cycles, longer until the pose estimation is ready), zero
                                  current; the reference follows the estimate */
#define MLC_STATE_RAMP 2       /* soft start: the controller holds the pose it took over at */
#define MLC_STATE_READY 3      /* controlling at full wrench: the host may give its reference */
#define MLC_STATE_LANDED 4     /* switched off by mlc_set_reference(pose NULL) */
#define MLC_STATE_PASSIVE 5    /* [control] enabled = 0: never controls, estimates only */
#define MLC_STATE_OVERHEAT 6   /* a drive is too hot: zero current, drives off */
#define MLC_STATE_ERROR 7      /* mlc_cycle failed or no valid coil currents (mlc_last_error), zero current */
MLC_API int mlc_state(MlcHandle* h);

#ifdef __cplusplus
}
#endif
#endif
