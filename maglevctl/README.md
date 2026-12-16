# maglevctl

`libmaglevctl.so` holds two independent parts with their own C APIs:

- **Controller** (`include/maglevctl.h`, `mlc_*`): controls the APM4330 mover on one tile or on an array of tiles
  (e.g. 3 x 4). The TwinCAT module calls it once per 4 kHz cycle with its data areas. It only controls: the reference
  (where the mover should be) comes from the host.
- **Trajectory planner** (`include/maglevtraj.h`, `mlt_*`): reference pose, velocity and acceleration per cycle from a
  program of targets. It does not know the controller; the host passes its output on with `mlc_set_reference`.

Controller cycle (`mlc_cycle`):


1. **Overheat check:** any drive temperature of any tile above 600 → zero current, drives off, until all are below 500.
2. **CoE state machine:** steps each tile's controlword until every tile reports "operation enabled" (4135).
3. **Compensation:** the coils' own field at the Hall sensors is predicted from the coil command and subtracted.
4. **Pose estimation:** pose and velocity of the mover from the Hall values (Gauss-Newton fit or pose network + filter).
5. **Start-up:** rest and settle at zero current, then a soft start; the controller holds the pose it took over at until the host gives a reference.
6. **Controller → actuation:** PID (or IMC), optionally + feed-forward → wrench → coil currents.
7. **Drive command:** d / q / phi per coil (q = 1: enable bit), slew limit, coil cap, power limit per tile (140 W, up to 240 W depending on its PSU), alphabeta.

Internals (diagrams, code layout, how to add a method): `docs/architecture.md`.

## Build

```bash
pip install tensorrt                 # TensorRT 11
sh tools/fetch_cuda_headers.sh       # once: CUDA 13 headers -> third_party/cuda
make                                 # -> build/libmaglevctl.so (controller and trajectory planner)
make test                            # smoke test without hardware
make bench                           # cycle times without hardware
```

## Controller API (`include/maglevctl.h`)

| Function | |
|---|---|
| `mlc_create(config, err, err_len)` | Reads the config, builds the controller, loads the pose network. Not real-time: TensorRT builds its engine here (up to a minute, the first time). NULL on error (text in `err`). |
| `mlc_create_with(config, overrides, err, err_len)` | The same; `overrides` is config text read after the file (e.g. `"[compensation]\nname = none\n"`). |
| `mlc_tiles(h)` | Number of tiles (rows x cols): the arrays of `in` and `out` must be sized for it. |
| `mlc_cycle(h, &in, &out, &info)` | One cycle. `in`, `out`: the module's input and output data (per tile, see "Tile arrays"); `out` is also an input: it must still hold the command of the previous cycle. 0 = ok, < 0 = error (zero current). |
| `mlc_state(h)` | State after the last cycle, see below. |
| `mlc_set_reference(h, pose, vel, acc)` | Reference from the next cycle on: pose `[x, y, z (mm), roll, pitch, yaw (deg)]`, velocity and acceleration (per s, s²; NULL = 0). `pose` NULL: the controller switches off (landed) until the drives are enabled again. A value that is not finite: -1, the reference stays. |
| `mlc_network_infer(h, in150, out8)` | Runs the pose network once on one tile's 150 values, to check an exported model. |
| `mlc_last_error(h)` | Text of the last error. |
| `mlc_log_start(h, dir, trajectory_config, err, err_len)` | Logs every cycle from now on to a new file in `dir`, see "Cycle log". Not real-time. 0 = ok. |
| `mlc_destroy(h)` | Frees the handle. Not real-time. |

States (`mlc_state`):

| State | |
|---|---|
| `MLC_STATE_DISABLED` | drives not enabled (CoE start-up), zero current |
| `MLC_STATE_SETTLING` | rest and settle (4500 cycles, longer until the pose estimation is ready), zero current; the reference follows the estimate |
| `MLC_STATE_RAMP` | soft start (200 cycles): the controller holds the pose it took over at |
| `MLC_STATE_READY` | controlling at full wrench: the host may give its reference, starting at `info.pos` |
| `MLC_STATE_LANDED` | switched off by `mlc_set_reference(h, NULL, ...)` |
| `MLC_STATE_PASSIVE` | `[control] enabled = 0`: never controls, estimates only (move the mover by hand) |
| `MLC_STATE_OVERHEAT` | a drive is too hot: zero current, drives off |
| `MLC_STATE_ERROR` | the last `mlc_cycle` failed or gave no valid coil currents (`mlc_last_error`), zero current |

The info area holds `pos` (pose estimate), `setpos` (reference), both mm / deg from the array's bottom-left corner
(the position is the mover's bottom-face centre), and `m_counter` (cycle counter; reset by the overheat shutdown and by
every CoE step). Angles: R = Rz(yaw) Ry(pitch) Rx(roll). `mlc_cycle` does no allocation, no file I/O and no locking.

A host with the trajectory planner as reference source:

```c
mlc_cycle(h, &in, &out, &info);
if (!started && mlc_state(h) == MLC_STATE_READY) { mlt_start(t, info.pos); started = 1; }
if (started) {
    state = mlt_step(t, 0.00025, pose, vel, acc);
    mlc_set_reference(h, state == MLT_LANDED ? NULL : pose, vel, acc);
}
```

## Trajectory planner API (`include/maglevtraj.h`)

| Function | |
|---|---|
| `mlt_create(config, err, err_len)` | Reads the limits and the program. Not real-time. NULL on error (text in `err`). |
| `mlt_create_with(config, overrides, err, err_len)` | The same; `overrides` is config text read after the file (e.g. `"[program]\nfile = programs/t2_single_axes.txt\n"`). |
| `mlt_start(t, pose)` | Starts the program at `pose` (the mover at rest, e.g. `info.pos` once the controller is ready). 0 = ok. |
| `mlt_step(t, dt_s, pose, vel, acc)` | Advances by `dt_s` and writes the reference pose, velocity and acceleration (6 values each). Returns `MLT_MOVING` (a move or hold runs), `MLT_AT_REST` (the program has ended; the last target is held), `MLT_LANDED` (the program has landed: switch the controller off), or -1 before `mlt_start`. |
| `mlt_move_to(t, target)` | One move to an absolute pose without the program. 0 = ok, -1 = a move or the program still runs. |
| `mlt_destroy(t)` | Frees the handle. Not real-time. |

Poses: `[x, y, z (mm), roll, pitch, yaw (deg)]` in the caller's frame (the controller's info frame); velocity and
acceleration per s and s² (Euler angle rates). `mlt_step` does no allocation and no file I/O.

```ini
[motion]                  # limits: x y z roll pitch yaw (mm, deg per s, s^2, s^3); x, y: limit of the planar magnitude
max_velocity = 100 100 5 5 5 90
max_acceleration = 200 200 20 20 20 180
max_jerk = 1000 1000 100 100 100 900
[program]
file = programs/t1_lift_hold_land.txt   # relative to the config; empty: no program (mlt_move_to only)
```

`configs/trajectory/beckhoff_default.ini` holds the Beckhoff TF5430 default dynamics (yaw: simulation value). A
program has one target per line, `x y z roll pitch yaw hold_s`: x, y from the centre of the 240 mm tile the mover
starts on; z = 0: the start height; `hold_s`: wait after the move; `#` comments. A last target with z = 0 lands.
`configs/trajectory/programs/`: `hover` (lift to 4 mm and hold), `t1`-`t4` (test trajectories: lift-hold-land, single
axes, combined, tile edges).

## Config

```ini
[tiles]
rows = 1                  # 1 x 1 = one tile, 3 x 4 = the 12-tile system
cols = 1
[compensation]
name = stator_cascade     # default | none (simulation without the coil field in the Hall data)
[estimator]
name = template           # template (default: Gauss-Newton fit with its own filter) | network | gauss_newton
[filter]
name = kalman             # network, gauss_newton: low_pass | kalman
[controller]
name = pid                # default, gains in [control] | imc
[feedforward]
name = none               # default | acceleration (reference acceleration x mass / inertia)
[control]
enabled = 1               # default | 0: never controls
```

`configs/apm4330.ini` is the template's config with its PID gains; `configs/thesis/` holds the thesis estimators
(networks in `data/thesis/`); `configs/trajectory/` the trajectory planner's config and programs.

## Tile arrays

* **Tile order:** tile `t = row * cols + col`; row 0 is the top row (largest y), col 0 the left column. For 3 x 4:

  ```
  y = 600 mm   |  0 |  1 |  2 |  3 |
  y = 360 mm   |  4 |  5 |  6 |  7 |
  y = 120 mm   |  8 |  9 | 10 | 11 |
                 x = 120  360  600  840 mm  (tile centres)
  ```

* **Data areas:** every per-tile field holds its values tile after tile: `hall_sens` 150 per tile, `temps` 6, `statusflag` 1, `psu_input_time_to_shutdown_ms` 1; `d`, `q`, `phi` 24, `alphabeta` 48, `controlword` 1.
* **Positions** (`pos`, `setpos`): mm from the array's bottom-left corner; for one tile (120, 120) is its centre.
* **Not modelled across tiles:** near a tile edge the neighbouring tile's coils also reach a sensor; the stator-field compensation only subtracts the tile's own coils.

## Pose networks

```ini
[network]                 # the template's start network
file = my_pose.onnx       # relative to the config file; no file = no network
backend = tensorrt        # tensorrt (GPU) | cpu (ONNX Runtime)
cuda_graph = 0            # 1: TensorRT runs as one recorded CUDA graph launch (faster)
```

TensorRT builds an engine from the .onnx on the first start and stores it next to it as `my_pose.onnx.plan`. A changed
.onnx rebuilds it.

* **Input:** float32 (1, 150), one tile's Hall values with the coils' field subtracted. Put any normalisation inside the model.
* **Output:** float32 (1, 8), `[x, y, z (m, centre of that tile = 0), uz_x, uz_y, uz_z, cos(4 yaw), sin(4 yaw)]`.

The template runs the network only when its fit has no track (at the start, after losing the mover), on the tile with
the strongest field. Without a network the fit starts at the centre of that tile and only finds a mover within about
7 mm / 10° of it. Export from PyTorch and check the library's result:

```python
sys.path.insert(0, "maglevctl/tools"); sys.path.insert(0, "maglevctl/python")
from export_onnx import export_pose_onnx
export_pose_onnx(my_model, "my_pose.onnx")        # also compares ONNX with torch

import maglevctl
ctl = maglevctl.Controller("my_config.ini")        # [network] file = my_pose.onnx
ctl.network_infer(hall150)                         # same backend as in the cycle
```

## Cycle log

`mlc_log_start(h, dir, trajectory_config, ...)` writes every cycle to
`<dir>/<date>_<time>_<config>_<trajectory program>.mlclog`, e.g. `20261216_140000_kf_log_mlp_t1_lift_hold_land.mlclog`: cycle time and its parts,
Hall values (raw and compensated), estimate before and after the filter, reference, wrench, integrators, coil command,
status. The header holds what was active (estimator, network, filter, sensors, controller) and the full text of the
config, the trajectory config and the program. Every start makes a new file; an existing one is never overwritten. The TwinCAT module logs to
`TCNC_MLC_LOG_DIR` (`""` = off) from every entry into OP until it leaves OP.

* **Real-time:** the cycle only copies its record into a buffer (~4 s); a normal-priority thread, not on the isolated
  CPU, writes the file. If the disk is too slow, records are dropped and counted (`dropped`).
* **Size:** ~6 MB/s per tile (~21 GB/h). The log stops when the disk has less than 50 GB free.

```bash
cd maglevctl/python
python -m maglevlog ../logs/<file>.mlclog                          # times, states
python -m maglevlog ../logs/<file>.mlclog --csv out.csv --every 40 # table, every 40th cycle
```

```python
import maglevlog
header, log = maglevlog.load("maglevctl/logs/<file>.mlclog")       # NumPy: log["pos"], log["hall_raw"], ...
```

## Run it in a simulation (Python)

```python
import maglevctl, maglevtraj                       # python/: one module per part, both load libmaglevctl.so
ctl = maglevctl.Controller("maglevctl/configs/apm4330.ini")
hall = my_sim.reset()                              # 150 raw Hall values per tile (ctl.tiles), incl. the coils' field
for k in range(n_cycles):
    r = ctl.cycle(hall)                            # drives enabled; r.d, r.q, r.phi (24 per tile), r.pos, r.setpos
    if ctl.state() == maglevctl.STATE_READY:
        ctl.set_reference(pose, vel, acc)          # e.g. from maglevtraj.Trajectory(...).step()
    hall = my_sim.step(r.d, r.q, r.phi)
```

The MagLevSim host of this repository: `../simulation/`.

## Run it on the tile (TwinCAT)

1. **Set the paths.** At the top of `twincat/NeuralControl.cpp`, set the paths to `build/libmaglevctl.so` and the config.
2. **What the module does.** It loads the library (PREOP -> SAFEOP), creates the controller on every entry into OP (so it starts from rest each time) and destroys it on leaving OP. In every cycle it copies its data areas to `mlc_cycle` and back. Without the library it sends zero current.
3. **Tile count.** The module takes it from its input data area (`hall_sens` has 150 per tile) and refuses a config with a different `[tiles]`. The per-tile fields (`statusflag`, `PSU_input_time_to_shutdown_ms`, `controlword`) can be single values (one tile) or arrays (one per tile).
4. **Reference.** Without a trajectory the controller holds the pose it took over at (the mover stays on the stator). For a trajectory, set `TCNC_MLT_CONFIG` (program file in its `[program] file`); the module takes the `mlt_*` functions from the same `libmaglevctl.so`. Once the controller is ready, the module starts the program at the estimate and passes its reference every cycle; when the program lands, the controller switches off. The program runs once per entry into OP; if the controller stops before (drives off, overheat), the module drops it.
5. **Time budget: 250 µs per cycle in total.** In simulation one cycle of the template takes ~60 µs on one tile, ~70 µs on 3 x 4. When the fit has no track it takes ~200 µs plus the network, at most every 4th cycle.
6. **Updating the library.** Do not replace `libmaglevctl.so` while TwinCAT has it loaded.
