# Architecture

For a short view with only the interfaces, see [architecture_overview.md](architecture_overview.md).

## Goal

The repository closes one control loop around the MagLevSim planar motor with the least code possible.
Every stage of the loop is exchangeable: Hall-field compensation, pose estimation, motion filtering, control, and actuation.
A stage depends only on its interface, never on another concrete stage.

The control logic is C++, because the same code will run on the real system.
Python only connects the C++ loop to the simulator (MagLevSim is a Python/PyTorch package).

## Layout

```
cpp/                              C++ library maglevcontrol (C++20, no third-party dependencies)
  CMakeLists.txt                  static library maglevcontrol + shared C interface maglevcontrol.dll/.so
  include/maglevcontrol/
    types.hpp                     Pose, Wrench, Axes, sizes per tile
    interfaces.hpp                abstract stage classes
    config.hpp                    parameter structs of the stages
    plant.hpp                     PlantModel (nominal plant), SensorWindow
    rotation.hpp                  Euler angles (MagLevSim convention), yaw branch
    control_loop.hpp              ControlLoop: init with the stages, then one step per cycle
    reference/                    piecewise_constant.hpp
    compensation/                 passthrough.hpp
    estimation/                   gauss_newton.hpp, hall_field_model.hpp, neural.hpp, oracle.hpp
    filtering/                    kalman.hpp, difference.hpp (difference, low-pass), bandwidth.hpp (Q from the controller)
    control/                      cascaded_pid.hpp, imc.hpp (gains from the plant and lambda)
    actuation/                    halbach_dq.hpp
    c_api.h                       C interface for hosts without C++ (the Python adapter)
  src/                            one .cpp per header, same directories

src/maglevclosedloop/             Python adapter
  config.py                       ClosedLoopConfig and all stage configs (user-facing values)
  plant.py                        nominal plant arrays from MagLevSim (the only user of MagLevSim internals)
  native.py                       ctypes binding: one Python class per C++ stage; builds cpp/ on first use
  factory.py                      default wiring: config -> ClosedLoop
  loop.py                         ClosedLoop: steps MagLevSim and the C++ ControlLoop
```

One directory per stage kind. Each stage class implements one interface of `interfaces.hpp`.

## Components

```mermaid
flowchart LR
  subgraph Plant["MagLevSim (submodule, Python)"]
    SIM[MagLevSim]
  end

  subgraph Adapter["maglevclosedloop (Python adapter)"]
    LOOP[ClosedLoop]
    REF[Reference]
  end

  subgraph Cpp["maglevcontrol (C++): ControlLoop"]
    CMP[CoilFieldCompensation]
    EST[PoseEstimator]
    MOT[MotionFilter]
    CTL[Controller]
    ACT[Actuation]
  end

  SIM -- "Hall counts (T,50,3)<br/>coil currents (T,24,3)" --> LOOP
  LOOP --> CMP
  CMP -- "mover-only Hall counts (T,50,3)" --> EST
  EST -- "estimated pose (6,) mm/deg" --> MOT
  MOT -- "pose (6,), velocity (6,)" --> CTL
  REF -- "reference pose (6,) mm/deg" --> CTL
  CTL -- "wrench (6,) N, N·m" --> ACT
  MOT -- "pose (6,)" --> ACT
  ACT -- "d/q/phi command (T,24,3)" --> LOOP
  LOOP --> SIM
```

`T` is the tile count (`grid_rows * grid_cols`). The reference is a C++ class too; the adapter evaluates it and passes the pose to the loop, because on the hardware the setpoint can come from outside.

| Stage | Interface method | Default implementation | Origin |
|---|---|---|---|
| Reference | `pose_mmdeg(time_s)` | `PiecewiseConstantReference` | new |
| Compensation | `compensate(hall, currents, compensated)` | `NoCoilFieldCompensation` (pass-through) | new |
| Pose estimation | `estimate(hall, prior, initial)` | `GaussNewtonPoseEstimator` or `NeuralPoseEstimator` | MagLevPoseEstimation (finite cuboid model with Hall element offsets; trained networks) |
| Motion filter | `predict()`, `update(pose)` → pose, velocity | `LinearKalmanFilter` (constant acceleration), `LowPassDifferenceFilter` or `FiniteDifferenceFilter` | MagLevPoseEstimation (`kf_ca_const_*`); low-pass and difference new |
| Control | `compute(pose, velocity, reference, achieved_wrench)` | `CascadedPidController`, gains by IMC (`control/imc.hpp`) | MagLevWhiteBox (`MimoController`, `ImcPidTuning`) |
| Actuation | `compute(wrench, pose, command)` → achieved wrench | `HalbachDqActuation` | MagLevWhiteBox (`ForceTransform`) |

With `coil_field_in_hall=False` (default) the plant uses `SimConfig.scaling_const_stator = 0`. The Hall data then hold only the mover field; the coil forces stay unchanged. The compensation stage is a pass-through until the coil field is switched on.

Current limits: MagLevSim limits each coil to |(d, q)| <= 19000 increments (d and q scaled together) and derates a tile above its power limit. The actuation applies the coil limit itself with lift priority (d first, q gets the rest) and returns the wrench the limited currents achieve. The controller uses it for anti-windup by back-calculation (k_aw = ki / kp). The tile power derating is not mirrored; it acts only far above hover power.

`OracleEstimator` returns a pose set from outside (`estimator="oracle"`). The adapter sets the simulator ground truth into it every cycle. Use it to test the other stages without estimation error.

The motion filter supplies the controller with pose and velocity (`motion_filter` switch).
`FiniteDifferenceFilter` passes the pose through and differentiates it; this amplifies estimation noise.
`LowPassDifferenceFilter` smooths that difference with a first-order low-pass (`cutoff_hz`); the pose stays unfiltered.
`LinearKalmanFilter` estimates pose and velocity per axis with a constant-acceleration (or constant-velocity) model and smooths the noise.

### Plant model

The C++ stages do not know MagLevSim. They get a `PlantModel` (`plant.hpp`): grid size, Hall sensor positions, Hall element offsets, coil centres and kinds, mover magnets, counts per tesla, coil limit, mass, inertia, damping, gravity, and the sample time.
In the simulation, `plant.py` takes these values from MagLevSim. On the hardware, they come from the hardware data.
`SensorWindow` finds the 50-sensor window under the mover from the sensor positions alone, so it works for any M x N grid.

### Kalman filter parameters

The filter is the same as `kf_ca_const_*` in MagLevPoseEstimation (`filtering/ekf.py`): constant acceleration, continuous white-noise process covariance Q, constant measurement covariance R, Joseph-form update. All values are SI (m, rad).

R describes the estimator, so each estimator config holds its own `KalmanConfig`:

| Estimator | Config | Tuned entry in `filter_tuning_seed20261029.json` |
|---|---|---|
| Gauss-Newton (and oracle) | `GaussNewtonConfig.kalman` (= `KalmanConfig` defaults) | `kf_ca_const_cpp_parallel_taylor_1_element_offsets` |
| Neural (log MLP) | `NeuralConfig.kalman` | `kf_ca_const_singleframe_log_mlp_700k` |

The values were fitted in MagLevPoseEstimation on `data/filter_tuning_seed20261029/motion` with 4 counts Hall noise (notebooks `experiments/05_hold_*` and `06_motion_*`): R from the estimator residuals, Q per axis group by minimal rollout RMSE.
The tuned Q minimizes the open-loop estimation error. In the closed loop its phase lag is too large: the filter bandwidth is about 6–11 Hz, the velocity loops reach about 33 Hz (x, y), 78 Hz (z), 180 Hz (roll, pitch), and 820 Hz (yaw). With the oracle estimator and the tuned Q the mover falls, even in pure hover.

Therefore Q follows the controller by default (`filtering/bandwidth.hpp`, `KalmanConfig.bandwidth_factor` in Python):

1. Velocity-loop bandwidth per axis: omega_c = kp / m (translation) or kp / I (rotation), from `CascadedPidConfig.velocity_kp` and the MagLevSim mass and inertia.
2. Filter bandwidth omega_f = `bandwidth_factor` x omega_c, at most a quarter of the Nyquist frequency.
3. Q = r · dt · omega_f^(2n), n = 2 (CV) or 3 (CA). The steady-state filter then has Butterworth poles at omega_f (checked in the tests).

R stays the tuned estimator value. `bandwidth_factor=None` uses the tuned `process_psd` instead.

Coupling as `FilteredPoseEstimator` in MagLevPoseEstimation, per cycle: the filter predicts; the estimator works on the sensor window around the last filtered pose and starts from the prediction (Gauss-Newton start value, network yaw branch); the filter moves the measurement to the yaw branch of the prediction, wraps the roll and pitch innovations, and updates. The first measurement sets the pose with covariance R.

| Method in `notebooks/experiments` (hold, motion) | `ClosedLoopConfig` |
|---|---|
| `cpp_parallel_taylor_1_element_offsets` | `estimator="gauss_newton"`, `motion_filter="lowpass"` or `"difference"` (only for the velocity) |
| `kf_ca_const_cpp_parallel_taylor_1_element_offsets` | `estimator="gauss_newton"`, `motion_filter="kalman"` |
| `singleframe_log_mlp_700k` | `estimator="neural"`, `motion_filter="lowpass"` or `"difference"` |
| `kf_ca_const_singleframe_log_mlp_700k` | `estimator="neural"`, `motion_filter="kalman"` |

Without the Kalman filter the prediction is the last pose, as in the notebook rollouts.

Remaining difference to the notebooks: Q follows the controller (bandwidth rule) instead of the open-loop tuning.

### Gauss-Newton estimator

`GaussNewtonPoseEstimator` inverts a mover-field model on the 50-sensor window. The model is injected as a `HallFieldModel`. The default `CuboidHallFieldModel` is the exact MagLevSim model (finite cuboid magnets, `cuboid_field_exact`); each Hall element has its own position offset. Its Jacobian is exact: forward-mode differentiation with dual numbers over the six pose coordinates. The least-squares step uses a Householder QR. Default: one step per cycle from the filter prediction, as `cpp_parallel_taylor_1` in MagLevPoseEstimation.

### Controller tuning

The cascade uses the IMC method of MagLevWhiteBox (`ImcPidTuning`, PT1 case), with the plant taken from the `PlantModel` instead of a system identification (`control/imc.hpp`):

| Step | Rule |
|---|---|
| Velocity plant per axis | m dv/dt = F − c v, so G(s) = K / (T s + 1) with K = 1/c, T = m/c (rotation: I, c_w) |
| Velocity loop (PI) | kp = m / lambda, ki = c / lambda: closed loop 1 / (lambda s + 1) |
| Position loop (P) | kp = 1 / lambda_position, lambda_position = 5 lambda (MagLevWhiteBox ratio) |
| Feed-forward | m g on Fz |

With the MagLevWhiteBox lambdas (4.8 ms xy, 0.9 ms tilt, 0.19 ms yaw) the formulas give its gains (test). Those lambdas suit the noise-free plant; with Hall noise the yaw loop (lambda below the 0.25 ms sample time) and the tilt loop amplify the velocity noise until the coils saturate.

`scripts/tune_controller.py` (removed; in the history at commit `579d43c`) chose lambda per axis group (xy, z, tilt, yaw) by closed-loop simulation: neural estimator, Kalman filter (Q from the bandwidth rule), 4 counts Hall noise, default scenario (hover, then 2 mm x step). A candidate is feasible when no requested coil command exceeds the MagLevSim limit (19000 increments); the smallest RMS tracking error among feasible candidates wins. Result: lambda = 5 ms (xy, tilt, yaw) and 2 ms (z). For xy the coil limit is the binding constraint.

`controller_tuning=None` uses the explicit `CascadedPidConfig` gains (MagLevWhiteBox values) instead.

## Neural pose estimation

`NeuralPoseEstimator` runs a network trained in MagLevPoseEstimation. It has three exchangeable parts:

```mermaid
flowchart LR
  H["Hall counts (T,50,3)"] --> W["SensorWindow<br/>50 sensors under the mover"]
  W --> N["input standardization"] --> NET["PoseNetwork<br/>(default MlpNetwork, float32)"] --> D["output de-standardization"] --> DEC["PoseDecoder"]
  DEC --> P["pose (6,) + window offset"]
  PRIOR["prior: last loop pose"] --> W
  INIT["initial: filter prediction"] --> DEC
```

| Part | Source | Default |
|---|---|---|
| Network (`PoseNetwork`) | checkpoint `model` (kind, hidden dims, activation, head) and `state_dict` | `MlpNetwork` of `DenseLayer`s; the dual head (translation, orientation) is stacked into one output layer. Other kinds raise `NotImplementedError` until ported |
| Input/output normalization | checkpoint `normalization` | per-component Hall statistics, per-output statistics |
| Output decoding | checkpoint `model.output_dim` and `data.uz_from_tilt` | `UnitVectorPoseDecoder` (8 outputs: body z-axis and 4-fold twist, yaw branch from the previous pose) or `DirectPoseDecoder` (6 outputs) |
| Sensor window | fixed: sensor lattice | window centre nearest the previous pose; works on any M x N grid |
| Hall units and axis order | fixed: training convention | counts, `[By, Bx, Bz]`, no coil field |

`native.NeuralPoseEstimator.from_checkpoint` reads the checkpoint in Python and hands the weights to C++. In C++, construct `NeuralPoseEstimator(plant, network, normalization, decoder)` directly.

Checkpoints live in `checkpoints/`. `scripts/slim_checkpoint.py` (removed; in the history at commit `579d43c`) reduced a training checkpoint from MagLevPoseEstimation to the inference part and kept the run name for provenance.
`checkpoints/logmlp_seed42.pt` is run `final_logmlp_mlp_2048-2048-1024_lr1e-4_cosine1000_seed42_1m` (best model, epoch 1000).

A neural estimator inside a Kalman filter is the combination `estimator="neural"` and `motion_filter="kalman"`; the filter then uses `NeuralConfig.kalman`.

## Interfaces

The interfaces are abstract C++ classes in `cpp/include/maglevcontrol/interfaces.hpp`.
A new stage derives from one of them and overrides its methods.

```mermaid
classDiagram
  class Reference {
    <<abstract>>
    pose_mmdeg(time_s) Pose
  }
  class CoilFieldCompensation {
    <<abstract>>
    compensate(hall_counts, coil_currents_abc, compensated)
  }
  class PoseEstimator {
    <<abstract>>
    estimate(hall_counts, prior_mmdeg, initial_mmdeg) Pose
  }
  class MotionFilter {
    <<abstract>>
    reset(initial_pose_mmdeg)
    predict() Pose
    update(pose_mmdeg) MotionEstimate
  }
  class Controller {
    <<abstract>>
    reset()
    compute(pose_mmdeg, velocity, reference_mmdeg, achieved_wrench) Wrench
  }
  class Actuation {
    <<abstract>>
    compute(wrench, pose_mmdeg, command) Wrench
  }
  class ControlLoop {
    init(compensation, estimator, motion_filter, controller, actuation, hall_value_count, initial_pose_mmdeg)
    reset(initial_pose_mmdeg)
    step(hall_counts, coil_currents_abc, reference_mmdeg, command) CycleResult
  }

  Reference <|-- PiecewiseConstantReference
  CoilFieldCompensation <|-- NoCoilFieldCompensation
  PoseEstimator <|-- GaussNewtonPoseEstimator
  PoseEstimator <|-- OracleEstimator
  PoseEstimator <|-- NeuralPoseEstimator
  class HallFieldModel {
    <<abstract>>
    linearize(world_pose, sensors, field, jacobian)
  }
  class PoseNetwork {
    <<abstract>>
    forward(input) outputs
  }
  class PoseDecoder {
    <<abstract>>
    decode(encoded, previous_pose) Pose
  }
  HallFieldModel <|-- CuboidHallFieldModel
  PoseNetwork <|-- MlpNetwork
  PoseDecoder <|-- UnitVectorPoseDecoder
  PoseDecoder <|-- DirectPoseDecoder
  GaussNewtonPoseEstimator *-- HallFieldModel
  NeuralPoseEstimator *-- PoseNetwork
  NeuralPoseEstimator *-- PoseDecoder
  MotionFilter <|-- LinearKalmanFilter
  MotionFilter <|-- LowPassDifferenceFilter
  MotionFilter <|-- FiniteDifferenceFilter
  Controller <|-- CascadedPidController
  Actuation <|-- HalbachDqActuation

  ControlLoop o-- CoilFieldCompensation
  ControlLoop o-- PoseEstimator
  ControlLoop o-- MotionFilter
  ControlLoop o-- Controller
  ControlLoop o-- Actuation
```

Arrays cross the interfaces as `std::span<const double>` (flat, row-major); outputs that depend on the grid size (compensated Hall data, coil command) are written to a caller-owned `std::span<double>`. `init` reserves all buffers, so a cycle allocates no memory.

### Dependency injection

Every dependency comes in from outside; no class creates its collaborators or reads global state.

| Class | Injected by | What |
|---|---|---|
| `ControlLoop` | `init` (references, not owned) | the five stages |
| Every stage | constructor | its config struct (`config.hpp`) and, where needed, the `PlantModel` |
| `GaussNewtonPoseEstimator` | constructor (owned) | `HallFieldModel` |
| `NeuralPoseEstimator` | constructor (owned) | `PoseNetwork`, `Normalization`, `PoseDecoder` |

The composition root (the place that builds the objects) is outside the library: `c_api.cpp` with `factory.py` in the simulation, the host program on the hardware.
`ControlLoop` has a default constructor and a separate `init`, because a hardware host may create its objects itself (two-phase set-up).

### Python adapter

`native.py` has one Python class per C++ stage with the same name and methods (torch tensors in and out). It calls the C interface `c_api.h` through ctypes. Each Python object owns one C++ object; the Python `ControlLoop` keeps its stages alive, because the C++ loop does not own them.
`ClosedLoop` (`loop.py`) holds the stage objects and injects them into a new `ControlLoop` in `run`, so a stage can be exchanged before a run.

## One control cycle (250 µs)

```mermaid
sequenceDiagram
  participant L as ClosedLoop (Python)
  participant S as MagLevSim
  participant K as ControlLoop (C++)
  participant C as Compensation
  participant E as PoseEstimator
  participant M as MotionFilter
  participant R as Controller
  participant A as Actuation

  L->>S: step(reference, command[k-1])
  Note over S: samples Hall data at the current pose,<br/>then integrates the rigid body
  S-->>L: Hall counts, coil currents
  L->>K: step(hall, currents, reference)
  K->>C: compensate(hall, currents)
  C-->>K: mover-only Hall counts
  K->>M: predict()
  M-->>K: prediction
  K->>E: estimate(hall, last pose, prediction)
  E-->>K: pose estimate
  K->>M: update(pose estimate)
  M-->>K: pose, velocity
  K->>R: compute(pose, velocity, reference, achieved wrench)
  R-->>K: wrench
  K->>A: compute(wrench, pose)
  A-->>K: command[k], achieved wrench
  K-->>L: command[k], cycle signals
```

The command of cycle `k` takes effect in cycle `k + 1`. This is one sample of transport delay, as on real hardware.
On the hardware, the host creates the stage objects and a `ControlLoop` itself, calls `ControlLoop::init` once with the stages, and then calls `ControlLoop::step` every cycle with the measured Hall data, the coil currents, and the reference. It sends the command to the drives.

## Configuration

```mermaid
flowchart TD
  CFG["ClosedLoopConfig<br/>(run.py)"]
  CFG -- "plant()" --> PLANT["maglevsim.SimConfig<br/>grid, noise, device, initial pose"]
  PLANT -- "plant.py" --> PM["C++ PlantModel"]
  CFG --> GN[GaussNewtonConfig]
  CFG --> NC[NeuralConfig]
  GN --> KF1[KalmanConfig]
  NC --> KF2[KalmanConfig]
  CFG --> LP[LowPassConfig]
  CFG --> IMC[ImcTuningConfig] --> PID[CascadedPidConfig]
  CFG --> HAL[HalbachActuationConfig]
  FAC["factory.build_closed_loop()"]
  CFG --> FAC
  PLANT --> FAC
  FAC --> LOOP[ClosedLoop]
```

`ClosedLoopConfig` holds every value a user changes: grid size, initial pose, reference schedule, duration, estimator, and motion filter.
`build_closed_loop` distributes these values to the stages; `native.py` copies each dataclass into the matching struct of `config.hpp`.
The numerical values live only in Python; the C++ structs have no defaults of their own.
The initial pose is set once and used for both the simulator reset and the estimator start value.

## Frames and units

| Quantity | Frame and unit |
|---|---|
| Pose at interfaces | global array frame, origin at the lower-left array corner: `[x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg]` |
| Estimator internals, `PlantModel` | MagLevSim world frame, origin at the array centre: metres, radians |
| Hall data | counts (20000 per tesla), axis order `[By, Bx, Bz]` |
| Wrench | `[Fx, Fy, Fz]` in N, `[Tx, Ty, Tz]` in N·m |
| Command | per coil `[d_incr, q_incr, electrical_angle_rad]` |

Units change only inside a stage. `plant.py` is the only module that uses MagLevSim internals (geometry helpers).

## Grid size (M x N)

No stage is limited to one tile:

- The Gauss-Newton estimator uses the 50-sensor window under the mover, as the network does.
- The neural estimator uses the 50-sensor window under the mover, which can span tiles.
- The actuation checks the coils of all tiles against the four Halbach arrays.
- The motion filter and the controller work on the global pose only.

The simulator start-up time grows with the tile count because MagLevSim precomputes the coil-to-sensor sensitivity matrix.

## Exchange a stage

1. Write a C++ class that derives from the interface in `interfaces.hpp`, in the directory of its stage kind. Add the source to `cpp/CMakeLists.txt`.
2. Add a create function to `c_api.h`/`c_api.cpp` and a Python class to `native.py`.
3. Construct `ClosedLoop` with it, or change the wiring in `factory.build_closed_loop`.
4. Add its parameters as a frozen dataclass in `config.py` and as a struct in `config.hpp` when it has any.
