# Project knowledge

Context for any agent that works in this repository. It collects facts that are not obvious from one file.
Read [../AGENTS.md](../AGENTS.md) for the rules and [architecture.md](architecture.md) for the design.
This page does not repeat the architecture. It says where things are, why they are so, and what is open.
Status: 2026-11-21. Facts come from the repository files. Items marked "not verified" are not checked.

## Purpose and context

- Part of a master thesis by Merlin Scholz. The repository is meant to be cited, so it stays small.
- It closes one control loop around the MagLevSim planar motor (XPlanar-like, moving magnet). Hardware is not used. The plant is a simulator.
- Sibling directories (same parent folder):
  - `MagLevPoseEstimation`: source of the pose estimators, the Kalman filter, the trained networks, and the datasets. Read-only.
  - `MagLevWhiteBox` (in `project_semester_III`): source of the controller, the IMC tuning, and the force transform. Read-only.
  - `MasterThesisLatex`: the thesis text. Not part of this work.
- `external/MagLevSim` is a git submodule of a private upstream repository (PhilippH18/MagLevSim). It has local uncommitted changes only (see "Open points").
- Remote of this repository: `Verschnupft/MagLevClosedLoop`. The working branch is `dev`; `main` is the main branch.

## Where things are

| Path | Content |
|---|---|
| `cpp/` | C++ library `maglevcontrol`: all stages, `ControlLoop`, C interface `c_api.h`. Layout in `architecture.md`. |
| `src/maglevclosedloop/` | Python adapter: config, plant arrays from MagLevSim, ctypes binding (`native.py`), wiring, simulator loop. |
| `run.py` | Entry point. Edit `CONFIG` (a `ClosedLoopConfig`), then run it. Prints per-axis errors. |
| `tests/test_stages.py` | All tests (through `native.py`): filters, actuation limits, anti-windup, IMC gains, Kalman bandwidth, estimators on a grid, oracle hover. |
| `checkpoints/logmlp_seed42.pt` | Neural estimator (log MLP, 2048-2048-1024, epoch 1000, run `final_logmlp_..._seed42_1m`). |
| `docs/notes/` | Discussion notes (currently the Euler-angle issue in MagLevSim). |

The repository holds only the C++ library and the Python adapter (with its tests and `run.py`).
The Python development scripts and their data were removed. They stay in the history at commit `579d43c`
(restore with `git checkout 579d43c -- scripts data`):

| Removed path | Content |
|---|---|
| `scripts/tune_controller.py` | Chooses the IMC lambda per axis group by closed-loop simulation. |
| `scripts/slim_checkpoint.py` | Reduces a training checkpoint from MagLevPoseEstimation to the inference part. |
| `scripts/generate_filter_dataset.py` | Records closed-loop runs (scenarios `hover`, `xy_small`, `xy_large`, `yaw_mixed`, `z_tilt`) to `data/filter_fit/*.npz`. |
| `scripts/generate_open_loop_dataset.py` | Runs the estimator on open-loop trajectories of MagLevPoseEstimation. Same schema. |
| `scripts/fit_filter_noise.py` | Fits Kalman Q and R offline on `data/filter_fit`. Writes `fit_<estimator>.json`. |
| `scripts/compare_filter_q.py` | Closed-loop check of Q candidates. Same scenarios and seed; only Q differs. |

## Run and check

All commands use the venv interpreter. Do not activate the venv.

```bash
.venv/Scripts/python run.py
.venv/Scripts/python -m pytest
.venv/Scripts/python -m ruff check .
```

Windows PowerShell form: `& .\.venv\Scripts\python.exe ...`. Python is 3.12 or newer. PyTorch comes from the CUDA 13.2 index (`pyproject.toml`).
The default scenario is a hover at `(120, 120, 4, 0, 0, 0)` mm/deg on one tile, then a 2 mm x step at 0.05 s.
The first import of `native.py` builds `cpp/build/` with CMake and Ninja from the venv (dev dependencies) and the C++20 compiler on `PATH`.
On this machine that is MinGW-w64 GCC 15.1 (`C:/msys64/mingw64/bin`); no MSVC is installed. The DLL is linked statically, so it needs no MinGW runtime DLLs.
The simulator dominates the run time (about 50 ms per cycle on CUDA).

## Decisions and the reasons for them

- **Control logic in C++, Python only as adapter.** The same stage code must run on the real system. `cpp/` has no third-party dependencies (C++20 standard library only), so it can move to another host. Python keeps only the adapter: simulator loop, user-facing config, binding, and its tests. Development scripts belong in other repositories.
- **C interface with ctypes, not pybind11.** The venv Python is an MSVC build and only MinGW GCC is installed; a ctypes DLL with an `extern "C"` interface works with any compiler (as `cpp/` in MagLevPoseEstimation). The C interface is also usable by hosts that cannot link C++.
- **Values only in Python.** The C++ config structs have no defaults, so the numbers exist once (`config.py`). For the hardware they must be passed in (open point 6).
- **Port checked against the Python version.** Before the port, all stages and 400-cycle closed loops (Gauss-Newton, neural, oracle) were recorded. The C++ stages agree to round-off (Gauss-Newton and oracle loop: 1e-13 mm; neural: 5e-5 mm, float32 summation order). `run.py` gives the same tracking errors as before.
- **Two-phase set-up of `ControlLoop`.** The hardware host may create objects itself (for example TwinCAT). So `ControlLoop` has a default constructor, `init(stages..., hall_value_count, initial_pose)`, and `step(...)` per cycle. It does not own the stages. Stages get their config and plant through the constructor.
- **Dependency inversion inside the estimators.** `GaussNewtonPoseEstimator` gets a `HallFieldModel` (default `CuboidHallFieldModel`), `NeuralPoseEstimator` a `PoseNetwork` (default `MlpNetwork`) and a `PoseDecoder`. Another field model (for example the harmonic model of MagLevPoseEstimation) or network kind needs no change in the estimator.
- **Stages are abstract C++ classes.** A stage knows only the interface types. `loop.py` and `factory.py` are the only users of the `MagLevSim` object.
- **Hall data have no coil field by default** (`coil_field_in_hall=False` sets `scaling_const_stator = 0`). The compensation stage is a pass-through. A real compensation is not written yet.
- **The Kalman filter Q follows the controller bandwidth** (`cpp/src/filtering/bandwidth.cpp`). The Q tuned for open loop in MagLevPoseEstimation has too much phase lag in closed loop. With the oracle estimator and that Q, the mover falls. R stays the tuned value per estimator.
- **IMC lambda is tuned by simulation, not taken from MagLevWhiteBox.** The WhiteBox lambdas suit a noise-free plant. With Hall noise, the yaw and tilt loops saturate the coils. Result: lambda 5 ms (xy, tilt, yaw), 2 ms (z). The xy loop is limited by the coil current limit.
- **Coil limit with lift priority.** Actuation limits each coil to 19000 increments (d first, q gets the rest). The controller uses back-calculation anti-windup (`k_aw = ki / kp`). The tile power derating of MagLevSim is not mirrored.
- **One sample of delay.** The command of cycle `k` acts in cycle `k + 1`. This is intended and matches the hardware.
- **Ground truth is for logging only.** The only stage that reads it is `OracleEstimator`, which exists to test the other stages without estimation error.

## Conventions to keep in mind

- Pose at all interfaces: `[x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg]` in the global array frame (origin at the lower-left corner). Estimator internals use the MagLevSim world frame (origin at the array centre) in m and rad. Convert only inside a stage.
- Hall counts: 20000 per tesla, axis order `[By, Bx, Bz]`. The training data of the networks use the same order.
- Hall noise in the closed-loop experiments: 4 counts.
- Yaw has branches. The estimator and the Kalman filter align the yaw to the branch of the prediction. Roll and pitch innovations are wrapped.
- Indentation is 2 spaces, line length 120 (Ruff).
- Commit messages are plain English, one imperative line. No Claude author or co-author line.

## Filter-noise fitting (paused, scripts removed)

Goal: find out whether an offline fit of Kalman Q and R can replace the bandwidth rule.
Data were in `data/filter_fit/` at commit `579d43c` (two seeds per scenario for the neural estimator, plus four open-loop trajectories and `fit_neural.json`).
Facts from `fit_neural.json`:

- R (measurement std at hover) is about 1.3e-5 m for x and y, 0.9e-5 m for z, and 2.4e-4 to 3.1e-4 rad for the angles.
- The Q fitted on open-loop data differs from the Q fitted on closed-loop data by many orders of magnitude (for example x: 4e-3 open, 1.3e3 closed).
- The true jerk in closed loop is much larger than in open loop (x: 6e3 vs 1e-5). Closed loop moves in steps, so the white-jerk model fits badly.

Interpretation (not verified): the open-loop Q is not usable in closed loop, which agrees with the bandwidth rule.
The tracked decision is still the bandwidth rule. No result from `compare_filter_q.py` was recorded.

## Open points

1. **Euler angles in MagLevSim.** `rotation_matrix_to_euler` is not the inverse of `euler_to_rotation_matrix`. A local fix exists in the submodule, uncommitted. See `notes/maglevsim_euler_angles.md`. It decides nothing yet: the right convention for the real hardware is not verified.
2. **Coil-field compensation.** Only the pass-through exists. With `coil_field_in_hall=True` the estimators see the coil field and degrade.
3. **Network kinds.** Only `PoseMLP` is ported. Other kinds in a checkpoint raise `NotImplementedError`.
4. **Real-time budget.** One cycle has 250 us. Measured on this PC (single thread, `-O3`): Gauss-Newton estimate 2.1 ms, neural estimate 4.6 ms; `-march=native` does not change this. The Gauss-Newton cost is the field model with dual numbers (transcendental functions); the network cost is the 2048 x 2048 float layer with a sequential sum. Both need optimization (for example chain rule with 3 derivatives and threads; blocked matrix-vector product or a BLAS) before hardware use.
5. **Grid larger than 1x1.** The stages are written for any M x N grid, and tests cover estimators and actuation. Long closed-loop runs on larger grids are not documented.
6. **Hardware host not decided.** The target (for example a TwinCAT 3 C++ module or a separate real-time PC) is not verified. TwinCAT C++ restricts the standard library and exceptions; the stages use `std::vector`, `std::span`, `std::shared_ptr` and throw on invalid set-up. The C++ side cannot read a checkpoint or a config file yet; weights and values come from Python.

## Working with this repository as an agent

- Read the file you change and its test first. The test file is short.
- Run the narrowest test first, then the full suite and Ruff.
- After a loop change, run a short hover simulation and report the per-axis error against ground truth (`run.py` does this).
- Never edit the reference repositories. Never commit in `external/MagLevSim`.
- Update `architecture.md` when an interface or a component changes. Update this page when a decision, a result, or an open point changes.
