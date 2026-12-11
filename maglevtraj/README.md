# maglevtraj

`libmaglevtraj.so` is the trajectory planner for the MagLev mover: per cycle a reference pose, velocity and
acceleration, from a program file of targets (jerk-limited moves on straight lines). It does not depend on the
controller: the host passes its output to `maglevctl` (`mlc_set_reference`). No dependencies besides a C++17 compiler.

## Build

```bash
make                                 # -> build/libmaglevtraj.so
```

## API (`include/maglevtraj.h`)

| Function | |
|---|---|
| `mlt_create(config, err, err_len)` | Reads the limits and the program. Not real-time. NULL on error (text in `err`). |
| `mlt_create_with(config, overrides, err, err_len)` | The same; `overrides` is config text read after the file (e.g. `"[program]\nfile = t2.txt\n"`). |
| `mlt_start(t, pose)` | Starts the program at `pose` (the mover at rest, e.g. `info.pos` once maglevctl is ready). 0 = ok. |
| `mlt_step(t, dt_s, pose, vel, acc)` | Advances by `dt_s` and writes the reference pose, velocity and acceleration (6 values each). Returns `MLT_MOVING` (a move or hold runs), `MLT_AT_REST` (the program has ended; the last target is held), `MLT_LANDED` (the program has landed: switch the controller off), or -1 before `mlt_start`. |
| `mlt_move_to(t, target)` | One move to an absolute pose without the program. 0 = ok, -1 = a move or the program still runs. |
| `mlt_destroy(t)` | Frees the handle. Not real-time. |

Poses: `[x, y, z (mm), roll, pitch, yaw (deg)]` in the caller's frame (maglevctl: info frame); velocity and
acceleration per s and s² (Euler angle rates). `mlt_step` does no allocation and no file I/O.

With maglevctl:

```c
mlc_cycle(h, &in, &out, &info);
if (!started && mlc_state(h) == MLC_STATE_READY) { mlt_start(t, info.pos); started = 1; }
if (started) {
    state = mlt_step(t, 0.00025, pose, vel, acc);
    mlc_set_reference(h, state == MLT_LANDED ? NULL : pose, vel, acc);
}
```

## Config and programs

```ini
[motion]                  # limits: x y z roll pitch yaw (mm, deg per s, s^2, s^3); x, y: limit of the planar magnitude
max_velocity = 100 100 5 5 5 90
max_acceleration = 200 200 20 20 20 180
max_jerk = 1000 1000 100 100 100 900
[program]
file = ../programs/t1_lift_hold_land.txt   # relative to the config; empty: no program (mlt_move_to only)
```

`configs/beckhoff_default.ini` holds the Beckhoff TF5430 default dynamics (yaw: simulation value). A program has one
target per line, `x y z roll pitch yaw hold_s`: x, y from the centre of the 240 mm tile the mover starts on; z = 0: the
start height; `hold_s`: wait after the move; `#` comments. A last target with z = 0 lands. `programs/`: `hover` (lift
to 4 mm and hold), `t1`-`t4` (test trajectories: lift-hold-land, single axes, combined, tile edges).

## Internals

`src/motion_profile.*`: one move, a jerk-limited S-curve on a straight line in all six axes at once (rest to rest).
`src/program.*`: the targets of the program file, one move per target, then its hold. `src/maglevtraj.cpp`: the C API.
Python bindings for the simulation: `python/maglevtraj/`. Style as maglevctl (C++17, `namespace mlt`, no exceptions,
no warnings).
