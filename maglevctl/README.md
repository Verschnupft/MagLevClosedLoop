# maglevctl

`libmaglevctl.so` is the controller for the APM4330 mover on one tile or on an array of tiles (e.g. 3 x 4). The
TwinCAT module calls it once per 4 kHz cycle with its data areas and does nothing else.

One cycle (`mlc_cycle`):

1. **Overheat check:** any drive temperature of any tile above 600 → zero current, drives off, until all are below 500.
2. **CoE state machine:** steps each tile's controlword until every tile reports "operation enabled" (4135).
3. **Stator-field compensation:** the coils' own field at the Hall sensors is predicted from the coil command and subtracted (per tile: a tile's coils → its own sensors).
4. **Pose:** a Gauss-Newton fit of the magnet model to the Hall values of the 24 sensors nearest the mover (any tile), on the CPU. If a pose network is configured, it gives the fit its start pose (ONNX file, run with TensorRT or on the CPU).
5. **PID → wrench:** rest, lift-off to 4 mm, then hover over the centre of the tile the mover rested on.
6. **Wrench → coil currents:** **your part**, `src/wrench_to_currents.cpp`. It is a placeholder for now: zero current, nothing lifts.
7. **Drive command:** d / q / phi per coil (q = 1: enable bit), slew limit, coil cap, power limit per tile (140 W, up to 240 W depending on its PSU), alphabeta.

## Files

```
include/maglevctl.h            the API: data areas + 6 functions
src/maglevctl.cpp              the cycle (steps 1-7), the limits and the sequence as constants at the top
src/wrench_to_currents.cpp     YOUR part (step 6); its interface: src/wrench_to_currents.hpp
src/controller.cpp/.hpp        PID (position per axis + gravity, attitude) and velocity filters
src/gauss_newton.cpp/.hpp      pose fit
src/gn_math.hpp                magnet field model used by the fit
src/network.cpp/.hpp           pose network: TensorRT (GPU) or ONNX Runtime (CPU)
src/so3.hpp                    rotation helpers
src/apm4330.h                  mover mass, inertia, centre of mass
src/config.hpp                 reads the config file
configs/apm4330.ini            config: tile array (rows x cols), pose network file, PID gains
data/apm4330/                  two example pose networks (.onnx)
twincat/NeuralControl.cpp/.h   the TwinCAT module
python/maglevctl/              Python bindings, to run the controller in a simulation
tools/export_onnx.py           PyTorch pose network -> .onnx
tools/fetch_cuda_headers.sh    downloads the CUDA headers for the build
tests/smoke.c                  test without hardware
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

## API (`include/maglevctl.h`)

| Function | |
|---|---|
| `mlc_create(config, err, err_len)` | Reads the config and loads the pose network. Not real-time: TensorRT builds its engine here (up to a minute, the first time). |
| `mlc_tiles(h)` | Number of tiles (rows x cols): the arrays of `in` and `out` must be sized for it. |
| `mlc_cycle(h, &in, &out, &info)` | One cycle. `in` and `out` point to the module's input and output data (per tile, see above), `info` is its info data area. `out` is also an input: it must still hold the command of the previous cycle. |
| `mlc_network_infer(h, in150, out8)` | Runs the pose network once on one tile's 150 values, to check an exported model. |
| `mlc_last_error(h)` | Text of the last error. |
| `mlc_destroy(h)` | Frees the handle. |

The info area holds:

* `pos`: pose estimate, mm / deg, from the array's bottom-left corner; the position is the bottom-face centre.
* `setpos`: reference, same units.
* `m_counter`: cycle counter; reset by the overheat shutdown and by every CoE step.

## Your part: wrench → coil currents

```cpp
bool wrench_to_currents(const WtcInput& in, float* uv);       // src/wrench_to_currents.cpp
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
