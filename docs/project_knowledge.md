# Project knowledge

Facts that are not obvious from one file: context, decisions with reasons, open points.
Rules: [../AGENTS.md](../AGENTS.md). Design: [architecture.md](architecture.md). Status: 2026-12-04.
Experiment results live in `../MagLevClosedLoopExperiments/results/` (plan `PLAN.md`, rules `PROTOCOL.md`); this page does
not repeat them.

## Context

- Part of the master thesis of Merlin Scholz; meant to be cited, so it stays small. The plant is the MagLevSim simulator.
- Read-only sibling sources: `MagLevPoseEstimation` (estimators, Kalman filter, networks, data), `MagLevWhiteBox` (in
  `project_semester_III`; controller, IMC tuning, force transform). `MasterThesisLatex` holds the thesis text.
- `external/MagLevSim` is a submodule of a private upstream (PhilippH18/MagLevSim) with local uncommitted changes only.
- Remote `Verschnupft/MagLevClosedLoop`, working branch `dev`.
- Removed development scripts (controller tuning, checkpoint slimming, filter-noise fitting) are in the history at
  commit `579d43c`.

## Run

```bash
cd python
.venv/Scripts/python run.py
.venv/Scripts/python -m pytest
.venv/Scripts/python -m ruff check .
```

CPU build: MinGW-w64 GCC 15 on `PATH`. CUDA build: `TENSORRT_ROOT=C:/Users/merli/tools/TensorRT-11.5.0.63` (TensorRT
11.5), MSVC 19.44 (found by `vswhere`), CUDA 12.6. This PC: RTX 3070 Ti, Ryzen 5 5600X. The simulator dominates the run
time (about 50 ms per cycle).

## Decisions

- **C++ for all control logic, ctypes C interface.** The same code must run on the hardware; the C interface works with
  any compiler and with hosts that cannot link C++. GPU stages (CUDA, TensorRT) in a separate target; they keep method
  and precision (FP64 Gauss-Newton, FP32 networks without TF32).
- **Values only in Python** (`config.py`); C++ structs have no defaults.
- **Controller: cascaded P/PI as in MagLevWhiteBox, without D part and without feed-forward.** Only the parameters
  differ from the reference work. Gains by IMC from the plant model; the integral time is limited as in SIMC
  (`Ti = min(m / c, 6 lambda)`) because pure IMC gives `Ti = m / c` = 0.7 s (slow load rejection, `ki` depends on the
  poorly known damping). lambda 5 ms (xy, tilt, yaw), 3 ms (z), position loop 4 times slower: chosen for margin
  against extra delay and current dynamics (`results/controller_tuning`). A velocity feed-forward was tried and removed
  (2026-11-29). Motion limits belong to the setpoint generator (`TrapezoidalMotionProfile`), not to the controller.
- **Kalman Q follows the controller bandwidth.** The open-loop Q of MagLevPoseEstimation lags too much in the loop
  (with the oracle and that Q the mover falls). E0: factor 5 best for x, y, tilt, yaw; factor 2 for z, so
  `bandwidth_factor` is per axis, default (5, 5, 2, 5, 5, 5) (2026-11-30). The low-pass cutoff keeps 5 on every axis
  (E0 tested only the Kalman filter).
- **Estimators are the thesis list** (`docs/estimators.md`, `config.ESTIMATORS`): a name fixes pose estimator and
  filter, no free combinations; single-frame estimators never get a Kalman filter (that is the `KF-` estimator).
  The oracle stays as a simulation-only extra.
- **Low-pass difference filter is back** for the single-frame estimators: the thesis
  compares a smoothed pose with the raw estimate, and Gauss-Newton starting from the previous estimate instead of the
  prediction. Its cutoff uses the same bandwidth factor rule as Kalman Q, so no separate tuning; the plain finite
  difference stays removed (velocity noise about sigma_z / dt, about 60 mm/s for Gauss-Newton).
- **B u in the Kalman prediction is on by default** (`KalmanConfig.control_input`, user decision 2026-12-04). Nominally
  about equal; with current dynamics it prevents a z limit cycle (E2). It deviates from the thesis filter (u = 0) and the
  thesis states it; an on/off run with the final controller confirms it.
- **R (and the open-loop Q) per pose estimator from the chapter-8 fit** (`Estimator.fit`, user decision 2026-12-04):
  the loop uses the same filter values as the thesis, also for Log-GNN and Log-Transformer-S.
- **Not in the loop:** Gauss-Newton-Center and KF-Log-MLP-Cov (user decision 2026-12-04).
- **`fast_field` stays** (GPU, opt-in approximation, at most 0.16 um / 0.07 mdeg noise free): faster for the hardware.
- **Timing:** command of cycle k acts in k+1; the Hall data of cycle k show the motion of the command of k-2, so the
  filter predicts with the achieved wrench of k-2 (verified in E2).
- **Ground truth only for logging and the oracle.**
- **Hardware host: TwinCAT 3 C++ (kernel module).** So the core has no exceptions (`Status`, built with
  `-fno-exceptions`) and reads its values from files (`export.py`: `parameters.txt`, `network.bin`;
  `ConfiguredLoop`). The coil-field compensation and an actuation that includes yaw come from the user later as
  finished stages.
- **Supervisor's template (branch `maglevctl`, 2026-12-09):** `maglevctl/` is the supervisor's controller, copied
  from `../maglevctl_student` (read-only reference); `simulation/` runs it in MagLevSim in WSL. Its TwinCAT module
  loads the Linux library with `dlopen` and calls TensorRT / ONNX Runtime from it, so the hardware host is TwinCAT on
  Linux with a user-space library, not a kernel module without CUDA (from the code, not yet confirmed). Next step:
  convert this repository's stages into that structure.
- **Motion sequence instead of sequence control** (2026-11-30): the parameter file holds a fixed list of (time, target)
  moves of the trapezoidal profile (`ScheduledMotionProfile`, `motion.*`), as offsets from the start pose;
  `export.py` lifts by 3 mm (z 1 to 4 mm) at 0 s and lands on the start height at 3 s. The host evaluates
  `ConfiguredLoop::reference()` and decides what follows `done` (e.g. command off after landing). No state machine, no
  event-driven steps.
- **Plausibility:** a rejected estimate is replaced by the filter prediction; after 20 rejections in a row (5 ms) the
  loop stops with a zero command until reset; the host decides what follows. Limits are untuned starting values.
- **Hardware start pose from the host** (2026-12-01): `ConfiguredLoop::init` takes it; the file has no start pose.
  Reason: on the real recordings of 2026-11-18 a fixed start (120/120/0) is 15-35 mm and up to 38 deg away, every
  estimate fails the innovation check and the loop stops after 20 cycles; Gauss-Newton alone also diverges from there
  in 2 of 5 cases. `ConfiguredInitialPose` gives the start pose: log MLP (needs no prior; first window around the
  field-weighted sensor centroid, refined once), mean of `initial_pose_frames` = 400 frames, yaw branch in [0, 90) deg.
  So `network.bin` is always written (the log MLP for Gauss-Newton).
- **A lying mover reads z 1.0 mm** in the model (5 real recordings inside the training range: z 1.00-1.03 mm, pitch
  about -0.25 deg). Spacer or model offset is not known; `export.py` uses z 1.0 as the lying height.
- **Real Hall data** (2026-11-18, coils off): largest value 2258 counts (0.11 T), noise std 5 counts per channel;
  CSV columns `bx, by` are swapped against the model order (`[By, Bx, Bz]` = CSV columns 1, 0, 2). Only the first 5
  recordings (z about 1 mm) are inside the training range; the others have a too small signal-to-noise ratio.

## Open points

1. **Actuation ignores yaw.** `HalbachDqActuation` uses only x, y, z for array offsets and commutation. Lift is lost at
   20-30 deg yaw; with current dynamics already at 7-8 deg for every controller tuning. The user gets an actuation that
   includes yaw; it becomes a new `Actuation` stage.
2. **Euler angles in MagLevSim.** `rotation_matrix_to_euler` is not the inverse of `euler_to_rotation_matrix`; local
   fix in the submodule, uncommitted (`notes/maglevsim_euler_angles.md`). The convention of the real hardware is not
   verified.
3. **Coil-field compensation.** Only the pass-through exists; the user gets the compensation logic.
4. **Hall calibration (E7).** 1 % remanence error gives about 85-90 um z bias, 1 % gain std about 54 um (y); the hardware
   needs about 0.1 % gain and 5-10 um position calibration, or an adaptive estimator.
5. **TwinCAT details.** TwinCAT kernel code needs its own math functions (`TcMath.h`: `sin_`, `sqrt_`, ...) instead of
   `<cmath>`; support of C++20, `std::span`, `std::vector` and `std::from_chars` depends on the TwinCAT version (not
   known yet). A math header as a switch is planned once the version is known. CUDA and TensorRT cannot run in the
   TwinCAT real-time context.
6. **Real-time budget.** On this PC: Gauss-Newton 114 us GPU (fast field 87 us), 1.5-2 ms CPU; CPU MLP 4.5 ms (6.6 M
   weights, plain loops); MLP 104 us TensorRT,
   GNN 165 us, CNN 285 us; p99 0.3-0.9 ms (Windows, WDDM). Not measured on the target. TensorRT builds its engine at
   start-up (2-8 s, no cache).
7. **Log-MLP position bias** of about 2 um / 1-2 mdeg over the position (E1, E3).
8. **z gravity offset:** IMC uses m g = 12.135 N of the plant model; on the hardware the real mass sets it.
9. **Freeze pending.** Controller (one confirmation run), then Kalman kappa and the low-pass factor (refit; E0
   tested only the Kalman filter) are frozen before thesis runs (`MagLevClosedLoopExperiments/PLAN.md`).
