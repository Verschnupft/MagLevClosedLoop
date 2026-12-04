# Architecture

## Goal

One closed control loop around the MagLevSim planar motor, with the least code possible. Every stage is exchangeable and
depends only on its interface. The control logic is C++ (it will run on the real system); Python only connects it to
the simulator.

## Layout

```
cpp/                              C++ library maglevcontrol (C++20, no third-party dependencies in the core)
  CMakeLists.txt                  static library, optional maglevcontrol_cuda (CUDA, TensorRT), C interface DLL
  include/maglevcontrol/
    types.hpp, config.hpp         Pose, Wrench, Axes; parameter structs of the stages
    status.hpp                    Status (error handling without exceptions), Checked (base of checked classes)
    interfaces.hpp                abstract stage classes
    plant.hpp                     PlantModel (nominal plant), SensorWindow
    rotation.hpp                  Euler angles (MagLevSim convention), yaw branch
    control_loop.hpp              ControlLoop: init with the stages, then one step per cycle; plausibility checks
    parameters.hpp                parameter text file and network file readers (hardware host)
    configured_loop.hpp           ConfiguredLoop: the CPU loop built from those files; ConfiguredInitialPose (hardware host)
    reference/                    piecewise_constant (steps), trapezoidal_motion (setpoint generator), scheduled_motion
    compensation/                 passthrough
    estimation/                   gauss_newton, hall_field_model, cuboid_field, neural, oracle, initial_pose;
                                  GPU: cuda_gauss_newton, tensorrt_network
    filtering/                    kalman, low_pass_difference, bandwidth (Q and cutoff from the controller)
    control/                      cascaded_pid, imc (gains from the plant and lambda)
    actuation/                    halbach_dq
    c_api.h                       C interface (used by the Python adapter)
  src/                            one .cpp (.cu for CUDA) per header

python/                           Python project (pyproject.toml, uv.lock, .venv): simulator host of the C++ loop
  src/maglevclosedloop/           Python adapter
    config.py                     ClosedLoopConfig and the stage configs (all user-facing values)
    plant.py                      plant arrays from MagLevSim (only user of MagLevSim internals)
    native.py                     ctypes binding, one class per C++ stage; builds cpp/ on first use
    factory.py                    default wiring: config -> ClosedLoop
    loop.py                       ClosedLoop: steps MagLevSim and the C++ ControlLoop
    parameters.py                 writes the parameter and network files from ClosedLoopConfig
  run.py, export.py               start the simulated loop; write the hardware parameter files
  tests/                          pytest tests
```

## Stages

```mermaid
flowchart LR
  SIM[MagLevSim] -- "Hall counts (T,50,3), coil currents" --> CMP[Compensation]
  CMP --> EST[PoseEstimator] -- pose --> MOT[MotionFilter] -- "pose, velocity" --> CTL[Controller]
  REF[Reference] -- "reference pose" --> CTL
  CTL -- wrench --> ACT[Actuation] -- "d/q/phi command (T,24,3)" --> SIM
  ACT -. "achieved wrench" .-> CTL
  ACT -. "achieved wrench (B u)" .-> MOT
```

`T` is the tile count. The host (the adapter) evaluates the reference and passes it to `ControlLoop::step`, because on
the hardware the setpoint can come from outside.

| Stage | Interface method | Implementations | Origin |
|---|---|---|---|
| Reference | `pose_mmdeg(time_s)` | `PiecewiseConstantReference` (steps, default); `TrapezoidalMotionProfile` (`move_to(target, time_s)`); `ScheduledMotionProfile` (fixed (time, target) moves) | new |
| Compensation | `compensate(hall, currents, out)` -> Status | `NoCoilFieldCompensation` (pass-through) | new |
| Pose estimation | `estimate(hall, prior, initial, pose)` -> Status | `GaussNewtonPoseEstimator` (CPU), `CudaGaussNewtonPoseEstimator` (GPU), `NeuralPoseEstimator` with `MlpNetwork` (CPU) or `TensorRtNetwork` (GPU), `OracleEstimator` | MagLevPoseEstimation |
| Motion filter | `predict(input_wrench)`, `update(pose or empty)` | `LinearKalmanFilter` (constant acceleration, default); `LowPassDifferenceFilter` (no pose smoothing) | MagLevPoseEstimation (`kf_ca_const_*`); new |
| Control | `compute(pose, velocity, reference, achieved_wrench)` | `CascadedPidController` (P position loop, PI velocity loop), gains by IMC | MagLevWhiteBox |
| Actuation | `compute(wrench, pose, command, achieved_wrench)` -> Status | `HalbachDqActuation` | MagLevWhiteBox (`ForceTransform`) |

- **Compensation:** with `coil_field_in_hall=False` (default) the Hall data hold only the mover field.
- **Gauss-Newton:** exact finite-cuboid model with one position per Hall element (element offsets), exact Jacobian by
  forward-mode dual numbers, Householder QR; one step per cycle from the filter prediction. The GPU version is the same
  in double precision (one CUDA graph per estimate). `fast_field=True` (GPU only, opt-in approximation) evaluates the
  field and its gradient once per sensor package and shifts it linearly to the three elements.
- **Neural:** network, input/output normalization and pose decoder come from the checkpoint; the 50-sensor window
  follows the last pose. TensorRT runs in float32 without TF32 (agrees with PyTorch float64 to 1e-5 mm/deg).
- **Kalman filter:** per axis, SI units, Joseph update; the measurement is moved to the yaw branch of the prediction.
  R is the chapter-8 fit of the pose estimator (`Estimator.fit` in `config.ESTIMATORS`; `KalmanConfig` values override
  it). Q follows the controller: filter bandwidth = `bandwidth_factor` (per axis) x velocity-loop bandwidth (kp / m),
  Q = r dt omega_f^6 (Butterworth poles at omega_f); `bandwidth_factor=None` uses the open-loop `process_psd` of the fit.
  `control_input=True` (default) adds the acceleration of the achieved wrench (B u) in the prediction.
- **Low-pass difference filter** (single-frame estimators, [estimators.md](estimators.md)): the estimate passes through
  unchanged; velocity = backward difference through a first-order low-pass, cutoff = `LowPassConfig.bandwidth_factor` (per axis) x
  velocity-loop bandwidth (as the Kalman rule). The prediction is the last estimate, so Gauss-Newton starts from the
  previous estimate.
- **Controller tuning (`control/imc.hpp`):** velocity plant m dv/dt = F - c v. kp = m / lambda;
  Ti = min(m / c, `integral_time_to_lambda_ratio` lambda) (SIMC; infinity gives pure IMC), ki = kp / Ti; position gain
  1 / (`position_to_velocity_ratio` lambda); m g on Fz. No velocity or acceleration feed-forward.
- **Actuation:** coil limit 19000 increments with lift priority (d first); the achieved wrench feeds the anti-windup
  (back-calculation, k_aw = ki / kp).
- **Setpoint generator:** `TrapezoidalMotionProfile` as PLCopen `MC_MoveAbsolute` per axis: maximum velocity,
  acceleration, deceleration at construction; a new target replaces a running move with a continuous setpoint. The axes
  move independently. `ScheduledMotionProfile` plans a fixed list of (time, target) moves at construction. With
  `ClosedLoopConfig.motion_profile` set, each `reference_schedule` entry starts a move; the parameter file always
  carries this sequence (`motion.*`) and `ConfiguredLoop::reference()` evaluates it (lift and landing for the hardware).

## One cycle (250 us)

`ControlLoop::step(hall, currents, reference, command)`: compensate, filter predict (achieved wrench of cycle k-2),
estimate (window around the last filtered pose, start from the prediction), filter update, controller, actuation.
The command of cycle k acts in cycle k+1 (one sample of transport delay, as on the hardware). MagLevSim samples the Hall
data before it integrates, so they show the motion driven by the command of cycle k-2. The oracle reads the pose after
the integration and is one sample ahead of the Hall data.

`ControlLoop` has a default constructor and `init(stages..., hall_value_count, plausibility, initial_pose)` (two-phase set-up for a
hardware host); it does not own the stages, and a cycle allocates no memory. Every stage gets its config and the
`PlantModel` through its constructor; the C++ structs have no defaults, the values live in `config.py`.

## Errors and plausibility

The core library has no exceptions (built with `-fno-exceptions`, as a TwinCAT kernel module): constructors record a
failed check in `status()` (`Checked`), cycle methods that can fail return a `Status`. `ControlLoop::init` refuses
stages with a failed check. The C interface turns a failed status into its error code; the GPU stages use exceptions
internally and report `kDeviceError`.

Each cycle `ControlLoop::step` checks the Hall data (finite, below `max_hall_counts`) before any stage computes with
them, then the estimate: stage status, finite, x/y/z range, tilt, innovation against the filter prediction
(`PlausibilityConfig`). A rejected estimate is replaced by the prediction (`MotionFilter::update` without a pose). After
`max_rejected_cycles` rejections in a row, or when a stage fails, the loop stops: zero command until `reset`.
`CycleResult` reports the rejection reason and count.

## Hardware host

`export.py` writes `parameters.txt` (`key = value`, the values `factory.py` gives the stages: plant, final controller
gains, Kalman Q or low-pass cutoff, actuation, plausibility, frames of the start pose, motion sequence as offsets from
the start pose) and `network.bin` (CPU MLP of the estimator, else the log MLP). The host reads both files into memory.
With the coils off it feeds Hall frames to `ConfiguredInitialPose` until `done` (`InitialPoseEstimator`: log MLP without
prior, mean over the frames, yaw in [0, 90) deg), then calls `ConfiguredLoop::init(text, network, compensation,
start_pose)`; the compensation is the host's. Unknown or missing keys fail with the key name. The CPU stages only; the GPU stages are not part of the files.

## Frames and units

| Quantity | Frame and unit |
|---|---|
| Pose at interfaces | global array frame, origin at the lower-left corner: `[x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg]` |
| Estimator internals, `PlantModel` | MagLevSim world frame, origin at the array centre: m, rad |
| Hall data | counts (20000 per tesla), `[By, Bx, Bz]` |
| Wrench | N, N m |
| Command | per coil `[d_incr, q_incr, electrical_angle_rad]` |

Every stage works for any M x N grid (sensor window and actuation use the global sensor and coil positions).

## Build

`native.py` builds `cpp/` on first use with CMake and Ninja from the venv. The core library builds without exceptions;
the C interface and the GPU target use them internally. With `TENSORRT_ROOT` set it builds the CUDA
variant (`cpp/build/cuda`, MSVC, CUDA, TensorRT); otherwise the CPU variant (`cpp/build/cpu`). GPU headers expose no
CUDA or TensorRT type; without the CUDA build the GPU create functions fail with a clear error.

## Exchange a stage

1. Derive a C++ class from the interface in `interfaces.hpp`, in the directory of its stage kind; add it to `CMakeLists.txt`.
2. Add a create function to `c_api.h`/`c_api.cpp` and a class to `native.py`.
3. Pass it to `ClosedLoop` or change `factory.build_closed_loop`; add its parameters to `config.py` and `config.hpp`.
