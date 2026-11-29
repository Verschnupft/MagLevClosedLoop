# Project knowledge

Facts that are not obvious from one file: context, decisions with reasons, open points.
Rules: [../AGENTS.md](../AGENTS.md). Design: [architecture.md](architecture.md). Status: 2026-11-29.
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
  (with the oracle and that Q the mover falls). E0: factor 5 best for x, y, tilt, yaw; factor 2 for z.
- **Low-pass difference filter is back** (`motion_filter="low_pass"`) for estimators without a Kalman filter: the thesis
  compares a smoothed pose with the raw estimate, and Gauss-Newton starting from the previous estimate instead of the
  prediction. Its cutoff uses the same bandwidth factor rule as Kalman Q, so no separate tuning; the plain finite
  difference stays removed (velocity noise about sigma_z / dt, about 60 mm/s for Gauss-Newton).
- **B u in the Kalman prediction is an option, default off** (`KalmanConfig.control_input`). Nominally about equal; with
  current dynamics it prevents a z limit cycle (E2). It deviates from the thesis filter (u = 0) and must be stated
  there when used.
- **`fast_field` stays** (GPU, opt-in approximation, at most 0.16 um / 0.07 mdeg noise free): faster for the hardware.
- **Timing:** command of cycle k acts in k+1; the Hall data of cycle k show the motion of the command of k-2, so the
  filter predicts with the achieved wrench of k-2 (verified in E2).
- **Ground truth only for logging and the oracle.**
- **Hardware host: TwinCAT 3 C++ (kernel module).** So the core has no exceptions (`Status`, built with
  `-fno-exceptions`) and reads its values from files (`export.py`: `parameters.txt`, `network.bin`;
  `ConfiguredLoop`). The coil-field compensation and an actuation that includes yaw come from the user later. No
  sequence control (lift-off, landing) for now.
- **Plausibility:** a rejected estimate is replaced by the filter prediction; after 20 rejections in a row (5 ms) the
  loop stops with a zero command until reset; the host decides what follows. Limits are untuned starting values.
- **Hardware start pose** 120/120/0/0/0/0 mm/deg: the mover lies in the tile centre (`export.py`).

## Open points

1. **Actuation ignores yaw.** `HalbachDqActuation` uses only x, y, z for array offsets and commutation. Lift is lost at
   20-30 deg yaw; with current dynamics already at 7-8 deg for every controller tuning. The user gets an actuation that
   includes yaw; it becomes a new `Actuation` stage.
2. **Per-axis bandwidth factor.** `bandwidth_factor` is one scalar; the z factor 2 of E0 needs a per-axis factor. The
   experiments pass explicit `process_psd` values instead.
3. **Euler angles in MagLevSim.** `rotation_matrix_to_euler` is not the inverse of `euler_to_rotation_matrix`; local
   fix in the submodule, uncommitted (`notes/maglevsim_euler_angles.md`). The convention of the real hardware is not
   verified.
4. **Coil-field compensation.** Only the pass-through exists; the user gets the compensation logic.
5. **Hall calibration (E7).** 1 % remanence error gives about 85-90 um z bias, 1 % gain std about 54 um (y); the hardware
   needs about 0.1 % gain and 5-10 um position calibration, or an adaptive estimator.
6. **TwinCAT details.** TwinCAT kernel code needs its own math functions (`TcMath.h`: `sin_`, `sqrt_`, ...) instead of
   `<cmath>`; support of C++20, `std::span`, `std::vector` and `std::from_chars` depends on the TwinCAT version (not
   known yet). A math header as a switch is planned once the version is known. CUDA and TensorRT cannot run in the
   TwinCAT real-time context.
7. **Real-time budget.** On this PC: Gauss-Newton 114 us GPU (fast field 87 us), 1.5-2 ms CPU; CPU MLP 4.5 ms (6.6 M
   weights, plain loops); MLP 104 us TensorRT,
   GNN 165 us, CNN 285 us; p99 0.3-0.9 ms (Windows, WDDM). Not measured on the target. TensorRT builds its engine at
   start-up (2-8 s, no cache).
8. **Network R.** GNN, transformer and CNN use the Kalman R of the log MLP (not tuned).
9. **Log-MLP position bias** of about 2 um / 1-2 mdeg over the position (E1, E3).
10. **z gravity offset:** IMC uses m g = 12.135 N of the plant model; on the hardware the real mass sets it.
