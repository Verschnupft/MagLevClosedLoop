# maglevctl internals

For developers and coding agents. Usage, build and API: `../README.md`.

The library has two independent parts: the controller (`include/maglevctl.h`, `src/core`, `src/stages`,
`src/support`) and the trajectory planner (`include/maglevtraj.h`, `src/trajectory`). Neither includes the other; the
host couples them (`mlc_set_reference`). The rest of this page is about the controller.

`mlc_cycle` runs one 250 µs cycle. Drive safety and the start-up are fixed code (`src/core/maglevctl.cpp`); the
methods in between are stages: abstract classes in `src/core/stages.hpp`, built by name from the config
(`[<stage>] name = ...`) in `src/core/factory.cpp`. The reference comes only from the host (`mlc_set_reference`).

## Control loop

```mermaid
block-beta
    columns 9
    space:4 FF["Feed-forward"] space:4
    space:9
    HOST["Host reference<br/>(e.g. trajectory planner)"] space SUM(("Σ")) space CTL["Controller"] space ADD(("+")) space ACT["Actuation"]
    space:9
    space:2 FIL["Pose filter"] space EST["Pose estimator"] space CMP["Compensation"] space PM["Planar motor"]
    HOST -- "p_ref, v_ref" --> SUM
    HOST -- "a_ref" --> FF
    SUM --> CTL
    CTL -- "W_fb" --> ADD
    FF -- "W_ff" --> ADD
    ADD -- "W" --> ACT
    ACT -- "i_dq" --> PM
    PM -- "y" --> CMP
    CMP -- "y_c" --> EST
    EST -- "z" --> FIL
    FIL -- "− p̂, v̂" --> SUM
```

`y`: Hall values; `y_c`: Hall values without the coil field; `z`: pose estimate of one frame; `p̂, v̂`: filtered
pose and velocity; `p_ref, v_ref, a_ref`: reference pose, velocity, acceleration (each linear and angular); `W_fb`:
feedback wrench; `W_ff`: feed-forward wrench (mass x linear, inertia x angular acceleration, the inertia turned with
the estimated attitude; `none` = 0); `W`: wrench, scaled by the soft start; `i_dq`: coil currents. Not drawn: the
Kalman filter gets the commanded wrench, the compensation the command that drives the coils.

## One cycle

```mermaid
flowchart TD
    IN([Hall values, drive status, last command,<br/>reference from the host]) --> SAFE{"Overheat?<br/>(fixed)"}
    SAFE -- yes --> ZERO[zero current, drives off] --> OUT
    SAFE -- no --> COE["CoE state machine (fixed)"] --> CMP[Compensation] --> POSE[Pose estimation] --> UP{"Start-up (fixed)"}
    UP -- "drives off, rest, settle,<br/>passive, landed" --> ZERO2[zero current] --> OUT
    UP -- "soft start, ready" --> CTL[Controller] --> FF[Feed-forward] --> ACT[Actuation] --> LIM["Drive limits (fixed)"] --> OUT([coil command, pose, reference, state])
```

Start-up once all drives are enabled: rest (500 cycles) and settle (4000, longer until the pose estimation reports
`ready()`) at zero current while the reference follows the estimate; then the controller holds that pose and the wrench ramps up over control cycles 100..200
(`MLC_STATE_RAMP`), then `MLC_STATE_READY`: the host starts its reference at `info.pos`. `mlc_set_reference(pose
NULL)` switches off until the drives are enabled again. `[control] enabled = 0`: never controls. No valid coil currents: zero current and `MLC_STATE_ERROR`.

## Stages

```mermaid
classDiagram
    direction LR
    class Stages
    class Compensation {
        <<interface>>
    }
    class PoseEstimation {
        <<interface>>
    }
    class Controller {
        <<interface>>
    }
    class Feedforward {
        <<interface>>
    }
    class Actuation {
        <<interface>>
    }
    class SensorSelection {
        <<interface>>
    }
    class PoseEstimator {
        <<interface>>
    }
    class PoseFilter {
        <<interface>>
    }
    Stages *-- Compensation
    Stages *-- PoseEstimation
    Stages *-- Controller
    Stages *-- Feedforward
    Stages *-- Actuation
    PoseEstimation ..> PoseEstimator
    PoseEstimation ..> PoseFilter
    PoseEstimator o-- SensorSelection
    Controller ..> PoseFilter : velocity bandwidth
```

A pose estimation is either closed (`estimation/closed`, e.g. the template's Gauss-Newton fit with its own EMA filter)
or modular (`estimation/modular`): a pose estimator with a pose filter. A pose estimator gets its sensor selection;
networks need the one they were trained on (ONNX metadata `sensor_selection`). The factory configures the controller
first and passes its velocity-loop bandwidth (`Controller::velocity_bandwidth`: PID k_d, IMC 1/lambda) to the pose
filter: the Kalman Q follows the controller (`[filter] bandwidth_ratio`).

## Code layout

```
include/maglevctl.h            the controller's C API: data areas + functions (the only interface outward)
include/maglevtraj.h           the trajectory planner's C API
src/core/                      fixed: maglevctl.cpp (cycle, start-up, drive limits as constants at the top),
                               stages.hpp (stage interfaces, data types), factory.cpp (config -> stages), config.hpp,
                               apm4330.h (mover mass, inertia, centre of mass)
src/stages/<stage>/            the exchangeable implementations, one folder per stage:
  compensation/                "stator_cascade", "none"
  estimation/closed/           "template" (Gauss-Newton fit + EMA filter)
  estimation/modular/          sensor selection + pose estimator + filter, incl. the start pose
    selection/ estimator/ filter/   "tile_window", "nearest" / "network", "gauss_newton" / "low_pass", "kalman"
  control/                     controllers "pid", "imc"; feed-forward "none", "acceleration"
  actuation/                   "halbach_dq" (wrench -> coil currents)
src/support/                   helpers: network/ (the only place with TensorRT / ONNX Runtime), util/ (Gauss-Newton
                               fit, magnet field model, rotations)
src/trajectory/                the trajectory planner (namespace mlt): motion_profile (one jerk-limited move),
                               program (targets of the program file), maglevtraj.cpp (C API)
configs/                       apm4330.ini (template, defaults), thesis/ (thesis estimators; networks in data/thesis/),
                               trajectory/ (planner limits and programs)
python/                        bindings for the simulation: maglevctl/ (controller), maglevtraj/ (planner)
tests/smoke.c, tools/bench.c   test and cycle times without hardware
third_party/nc/                magnet model, Hall sensor positions, stator-field model
```

## Rules

- A new method: a class implementing the interface in `stages.hpp`, its own .cpp/.hpp in its stage folder, one line
  in `factory.cpp` (the Makefile builds every .cpp). A stage does not include another concrete stage.
- Style of the template: C++17, 4 spaces, `namespace mlc` (planner: `mlt`), no exceptions (`bool` + error text), config in `.ini`,
  only the C API outward, no warnings. Per cycle: no allocation, no file I/O, no locks.
- The template estimator stays a closed, bit-exact reference. GPU only through TensorRT; keep the networks' precision.
- Keep this file and the API tables in `../README.md` in line with the code.

Actuation interface (`Actuation::compute`, the student's part in the template): in `WtcInput` the wrench (world frame,
N with gravity, N m about the CoM) and the pose (`p` in m, centre of the tile array = 0, `com`, `R`, `vel`, `omega`,
`rows`, `cols`); out `uv[48 t + i] = u_i`, `uv[48 t + 24 + i] = v_i` of coil unit i of tile t (1 = 19000 increments),
units far from the mover 0; `false` gives zero current. The drive limits are applied after it.
