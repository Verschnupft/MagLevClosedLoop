# maglevctl

`libmaglevctl.so` is the controller for the APM4330 mover on one tile or on an array of tiles (e.g. 3 x 4). The
TwinCAT module calls it once per 4 kHz cycle with its data areas and does nothing else.

One cycle (`mlc_cycle`). Steps 1, 2 and 7 are fixed; steps 3-6 are exchangeable stages (abstract classes in
`src/core/stages.hpp`, chosen in the config, see "Stages"):

1. **Overheat check:** any drive temperature of any tile above 600 → zero current, drives off, until all are below 500.
2. **CoE state machine:** steps each tile's controlword until every tile reports "operation enabled" (4135).
3. **Compensation:** the coils' own field at the Hall sensors is predicted from the coil command and subtracted (per tile: a tile's coils → its own sensors).
4. **Pose estimation:** pose and velocity for the controller. The template's: a Gauss-Newton fit of the magnet model to the 24 sensors nearest the mover (CPU; an optional start network gives the start pose) with an EMA velocity filter. Or a pose estimator (pose network, or the Gauss-Newton fit on a sensor selection) with a filter (low-pass or Kalman).
5. **Sequence:** rest, lift-off to 4 mm, then hover over the centre of the tile the mover rested on. Or `external`: the reference the host passes with `mlc_set_reference` (e.g. from the trajectory planner, `../trajectory/`).
6. **Controller → actuation:** PID (or IMC cascade), optionally + feed-forward → wrench → coil currents (`src/stages/actuation/`).
7. **Drive command:** d / q / phi per coil (q = 1: enable bit), slew limit, coil cap, power limit per tile (140 W, up to 240 W depending on its PSU), alphabeta.

## Files

```
docs/architecture.md           control loop, cycle and class diagrams (keep in line with the code)
docs/experiments.md            experiments on the real system
include/maglevctl.h            the API: data areas + functions
src/core/maglevctl.cpp         the cycle (steps 1-7), the fixed limits as constants at the top
src/core/stages.hpp            the stage interfaces and their data types
src/core/factory.cpp/.hpp      builds the stages named in the config
src/core/config.hpp            reads the config file
src/core/apm4330.h             mover mass, inertia, centre of mass
src/stages/                    the exchangeable stages, one folder each (add a method here + one line in the factory)
  compensation/                compensations "stator_cascade", "none"
  estimation/closed/           closed pose estimations: "template" (Gauss-Newton fit + EMA filter)
  estimation/modular/          pose estimation of sensor selection + pose estimator + filter (incl. the start pose)
    selection/                 sensor selections "tile_window", "nearest"; 50-sensor window for the networks
    estimator/                 pose estimators "network", "gauss_newton" (the template's fit, exchangeable)
    filter/                    filters "low_pass", "kalman"
  sequence/                    sequences "lift_off", "passive", "external"
  control/                     controllers "pid" (position per axis + gravity, attitude), "imc"; feed-forward "none",
                               "acceleration"
  actuation/                   actuation "halbach_dq"
src/support/                   helpers the stages use
  network/                     pose network: TensorRT (GPU) or ONNX Runtime (CPU); ONNX metadata + output decoding
  util/                        pose fit (Gauss-Newton + magnet field model), rotation helpers
configs/apm4330.ini            config: tile array (rows x cols), pose network file, PID gains
configs/thesis/                configs of the thesis estimators (networks in data/thesis/)
data/apm4330/                  two example pose networks (.onnx)
twincat/NeuralControl.cpp/.h   the TwinCAT module
python/maglevctl/              Python bindings, to run the controller in a simulation
tools/export_onnx.py           PyTorch pose network -> .onnx
tools/fetch_cuda_headers.sh    downloads the CUDA headers for the build
tests/smoke.c                  test without hardware
tools/bench.c                  cycle times without hardware (make bench; or build/bench [-n N] <config.ini> ...)
tools/hw_info.sh               CPU, GPU, driver and library versions of this machine (for the thesis)
third_party/nc/                data: magnet model, Hall sensor positions, stator-field model
third_party/tensorrt, onnxruntime   headers / library
```

## Build

```bash
pip install tensorrt                 # TensorRT 11
sh tools/fetch_cuda_headers.sh       # once: CUDA 13 headers -> third_party/cuda
make                                 # -> build/libmaglevctl.so
make test                            # smoke test
```

## Tile arrays

```ini
[tiles]
rows = 3                  # 1 x 1 = one tile, 3 x 4 = the 12-tile system
cols = 4
```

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

## Stages

```ini
[compensation]
name = stator_cascade     # default | none (simulation without the coil field in the Hall data)
[estimator]
name = template           # template (default: own sensors, own filter) | network | gauss_newton (iterations = 1, start_iterations = 4)
network = ../data/thesis/logmlp.onnx   # network: ONNX file, backend = tensorrt | cpu, cuda_graph = 0 | 1,
start_frames = 400                     #   start pose = mean over this many frames
[sensors]                 # tile_window (default: the 50 sensors of the window) | nearest (count = N around the mover); networks: as trained
name = tile_window
[filter]                  # network, gauss_newton: low_pass (cutoff_rad_s) | kalman (process_psd, measurement_std, ...)
name = kalman
[sequence]
name = lift_off           # default | passive (no current; move the mover by hand, the pose is still estimated)
                          # | external (reference from the host: mlc_set_reference)
[controller]
name = pid                # default, gains in [control] | imc (lambda_s, ...; src/stages/control/controller.hpp)
[feedforward]
name = none               # default | acceleration (reference acceleration x mass / inertia)
[actuation]
name = halbach_dq         # default
```

`mlc_create` builds the stages from the config (`src/core/factory.cpp`); the host injects nothing.
`mlc_create_with(config, overrides, ...)` reads extra config text after the file (the simulation uses it for
`[compensation] name = none`). A new method: a class that implements the interface in `src/core/stages.hpp`, its
own .cpp/.hpp in the stage's folder under `src/stages/`, and one line in `src/core/factory.cpp` (the Makefile builds every .cpp).

## API (`include/maglevctl.h`)

| Function | |
|---|---|
| `mlc_create(config, err, err_len)` | Reads the config and loads the pose network. Not real-time: TensorRT builds its engine here (up to a minute, the first time). |
| `mlc_tiles(h)` | Number of tiles (rows x cols): the arrays of `in` and `out` must be sized for it. |
| `mlc_cycle(h, &in, &out, &info)` | One cycle. `in` and `out` point to the module's input and output data (per tile, see above), `info` is its info data area. `out` is also an input: it must still hold the command of the previous cycle. |
| `mlc_network_infer(h, in150, out8)` | Runs the pose network once on one tile's 150 values, to check an exported model. |
| `mlc_last_error(h)` | Text of the last error. |
| `mlc_set_reference(h, pose, vel, acc)` | Reference for `[sequence] name = external`, from the next cycle on (vel, acc may be NULL; pose NULL: controller off after landing). |
| `mlc_controlling(h)` | 1 while the controller runs at full wrench: then the host may start its trajectory. |
| `mlc_destroy(h)` | Frees the handle. |

The info area holds:

* `pos`: pose estimate, mm / deg, from the array's bottom-left corner; the position is the bottom-face centre.
* `setpos`: reference, same units.
* `m_counter`: cycle counter; reset by the overheat shutdown and by every CoE step.

## Your part: wrench → coil currents

```cpp
bool wrench_to_currents(const WtcInput& in, float* uv);       // src/stages/actuation/wrench_to_currents.cpp
```

* **In:** `in.wrench` (world frame; N with gravity included, N m about the centre of mass) and the pose: `in.p` (m, centre of the tile array = 0), `in.com`, `in.R`, `in.vel`, `in.omega`; the array: `in.rows`, `in.cols`.
* **Out:** 48 values per tile, tile after tile: `uv[48 t + i] = u_i`, `uv[48 t + 24 + i] = v_i`, the alpha / beta current of coil unit i of tile t, where 1 = 19000 increments. Units far from the mover: 0.
* **Return:** `false` gives zero current in this cycle.
* **Limits:** they are applied after your function.
* **Real-time:** it runs every cycle, so no memory allocation, no file I/O, no locks.

## Pose networks

```ini
[network]
file = my_pose.onnx       # relative to the config file; no file = no network
backend = tensorrt        # tensorrt (GPU) | cpu (ONNX Runtime)
cuda_graph = 0            # 1: TensorRT runs as one recorded CUDA graph launch (faster); make CUDA_GRAPH=0 removes it
```

TensorRT builds an engine from the .onnx on the first start and stores it next to it as `my_pose.onnx.plan`. Delete the
.plan after changing the .onnx.

* **Input:** float32 (1, 150), one tile's Hall values with the coils' field subtracted. Put any normalisation inside the model.
* **Output:** float32 (1, 8), `[x, y, z (m, centre of that tile = 0), uz_x, uz_y, uz_z, cos(4 yaw), sin(4 yaw)]`.

The network runs only when the fit has no track: at the start, and after the fit lost the mover. On an array it gets
the tile with the strongest field. Without a network the fit starts at the centre of that tile and only finds a mover
within about 7 mm / 10° of it.

Export from PyTorch, then check the library's result against your model:

```python
sys.path.insert(0, "maglevctl/tools"); sys.path.insert(0, "maglevctl/python")
from export_onnx import export_pose_onnx
export_pose_onnx(my_model, "my_pose.onnx")        # also compares ONNX with torch

import maglevctl
ctl = maglevctl.Controller("my_config.ini")        # [network] file = my_pose.onnx
ctl.network_infer(hall150)                         # same backend as in the cycle
```

## Run it in a simulation (Python)

```python
import maglevctl
ctl = maglevctl.Controller("maglevctl/configs/apm4330.ini")
hall = my_sim.reset()                              # 150 raw Hall values per tile (ctl.tiles), incl. the coils' field
for k in range(n_cycles):
    r = ctl.cycle(hall)                            # drives enabled; r.d, r.q, r.phi (24 per tile), r.pos, r.setpos
    hall = my_sim.step(r.d, r.q, r.phi)
```

## Run it on the tile (TwinCAT)

1. **Set the paths.** At the top of `twincat/NeuralControl.cpp`, set the paths to `build/libmaglevctl.so` and the config.
2. **What the module does.** It loads the library, then in every cycle copies its data areas to `mlc_cycle` and back. Without the library it sends zero current.
3. **Tile count.** The module takes it from its input data area (`hall_sens` has 150 per tile) and refuses a config with a different `[tiles]`. The per-tile fields (`statusflag`, `PSU_input_time_to_shutdown_ms`, `controlword`) can be single values (one tile) or arrays (one per tile).
4. **Time budget: 250 µs per cycle in total.** In simulation one cycle takes ~60 µs on one tile, ~70 µs on 3 x 4, without your part (the stator-field model runs only on tiles with current). When the fit has no track it takes ~200 µs plus the network, at most every 4th cycle.
5. **Updating the library.** Do not replace `libmaglevctl.so` while TwinCAT has it loaded.
6. **Trajectories (optional).** Build `../trajectory/` (`make`), add `../trajectory/include` to the module's include path, set `TCNC_MLT_LIB_PATH` and `TCNC_MLT_CONFIG` (program file in its `[program] file`) and use a maglevctl config with `[sequence] name = external`. Once the controller has taken over, the module starts the program at the estimate and passes its reference with `mlc_set_reference` every cycle; when the program lands, the controller switches off. The program runs once per module start; if the controller stops before (drives off, overheat), the module drops it. Empty paths: the controller's own sequence.
