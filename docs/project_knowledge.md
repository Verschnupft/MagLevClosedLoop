# Project knowledge

Context for any agent that works in this repository. It collects facts that are not obvious from one file.
Read [../AGENTS.md](../AGENTS.md) for the rules and [architecture.md](architecture.md) for the design.
This page does not repeat the architecture. It says where things are, why they are so, and what is open.
Status: 2026-11-29. Facts come from the repository files. Items marked "not verified" are not checked.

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
| `checkpoints/log{gnn,transformer_s,cnn}_seed42.pt` | GNN 640x5, set transformer 320x2h8 (Transformer-S of the thesis), CNN 48-96-192-368-512 k5 (final seed-42 log runs; TensorRT runtime only). Slimmed with `slim_checkpoint.py` from commit `579d43c`. The 320x5h8 transformer was removed on 2026-11-28 (the thesis keeps only Transformer-S for the target). |
| `docs/notes/` | Discussion notes (currently the Euler-angle issue in MagLevSim). |
| `docs/closed_loop_experiment_plan.md` | Plan for the quantitative closed-loop experiments (Q fit, B*u filter, bias map, latency, ...). Scripts go to the sibling repository `MagLevClosedLoopExperiments`. |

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
The first import of `native.py` builds the library with CMake and Ninja from the venv (dev dependencies).
Without `TENSORRT_ROOT`: CPU variant in `cpp/build/cpu` with the C++20 compiler on `PATH` (here MinGW-w64 GCC 15.1, `C:/msys64/mingw64/bin`; linked statically, no MinGW runtime DLLs).
With `TENSORRT_ROOT` (here `C:/Users/merli/tools/TensorRT-11.5.0.63`, TensorRT 11.5 for CUDA 12.9): CUDA variant in `cpp/build/cuda` with MSVC 19.44 (Visual Studio 2022 Build Tools, found by `vswhere`) and CUDA 12.6 (`CUDA_PATH`). `native.py` puts the TensorRT and CUDA `bin` directories on `PATH` (TensorRT loads its builder resources by name). The variable is not set permanently; set it in the shell (or with `setx`).
GPU of this machine: RTX 3070 Ti (sm_86, 8 GB, Windows WDDM driver model). CPU: Ryzen 5 5600X.
The simulator dominates the run time (about 50 ms per cycle on CUDA).

## Decisions and the reasons for them

- **Control logic in C++, Python only as adapter.** The same stage code must run on the real system. The core of `cpp/` has no third-party dependencies (C++20 standard library only), so it can move to another host.
- **GPU stages with CUDA and TensorRT (user decision 2026-11-25).** The target hardware has an NVIDIA GPU. Central libraries are allowed; the GPU stages are in the separate target `maglevcontrol_cuda`, and their headers hide all CUDA/TensorRT types. Optimizations must keep the method and the precision: double precision for Gauss-Newton, float32 without TF32 for the networks, no lookup tables. The networks are defined layer by layer in C++ with the TensorRT network API from the checkpoint weights (no ONNX export, no dependency on MagLevPoseEstimation code). Checked: CUDA Gauss-Newton = CPU to 1e-13 mm; TensorRT poses = PyTorch float64 to 1e-5 mm/deg for all four networks. Python keeps only the adapter: simulator loop, user-facing config, binding, and its tests. Development scripts belong in other repositories.
- **C interface with ctypes, not pybind11.** The venv Python is an MSVC build and at first only MinGW GCC was installed (MSVC now exists for the CUDA build; the C interface stays); a ctypes DLL with an `extern "C"` interface works with any compiler (as `cpp/` in MagLevPoseEstimation). The C interface is also usable by hosts that cannot link C++.
- **Values only in Python.** The C++ config structs have no defaults, so the numbers exist once (`config.py`). For the hardware they must be passed in (open point 6).
- **Port checked against the Python version.** Before the port, all stages and 400-cycle closed loops (Gauss-Newton, neural, oracle) were recorded. The C++ stages agree to round-off (Gauss-Newton and oracle loop: 1e-13 mm; neural: 5e-5 mm, float32 summation order). `run.py` gives the same tracking errors as before.
- **Two-phase set-up of `ControlLoop`.** The hardware host may create objects itself (for example TwinCAT). So `ControlLoop` has a default constructor, `init(stages..., hall_value_count, initial_pose)`, and `step(...)` per cycle. It does not own the stages. Stages get their config and plant through the constructor.
- **Dependency inversion inside the estimators.** `GaussNewtonPoseEstimator` gets a `HallFieldModel` (default `CuboidHallFieldModel`), `NeuralPoseEstimator` a `PoseNetwork` (default `MlpNetwork`) and a `PoseDecoder`. Another field model (for example the harmonic model of MagLevPoseEstimation) or network kind needs no change in the estimator.
- **Stages are abstract C++ classes.** A stage knows only the interface types. `loop.py` and `factory.py` are the only users of the `MagLevSim` object.
- **Hall data have no coil field by default** (`coil_field_in_hall=False` sets `scaling_const_stator = 0`). The compensation stage is a pass-through. A real compensation is not written yet.
- **The Kalman filter Q follows the controller bandwidth** (`cpp/src/filtering/bandwidth.cpp`). The Q tuned for open loop in MagLevPoseEstimation has too much phase lag in closed loop. With the oracle estimator and that Q, the mover falls. R stays the tuned value per estimator.
  Experiment E0 (`MagLevClosedLoopExperiments/results/e0/README.md`, 2026-11-23) confirms the rule with data: factor 5 is the best tested factor for x, y, roll, pitch and yaw, for both estimators; for z, factor 2 is better (z deviation from the oracle run 6 um instead of 11-12 um, mostly a smaller mean z sag). A Q fitted in shadow mode (against the truth or from the innovations, both give the same Q) is 1.3 to 3 decades too small for the loop and drives z into a 100 Hz limit cycle. The code still uses factor 5 on all axes (one scalar `bandwidth_factor`); see open point 7.
- **IMC lambda is tuned by simulation, not taken from MagLevWhiteBox.** The WhiteBox lambdas suit a noise-free plant. With Hall noise, the yaw and tilt loops saturate the coils.
- **Controller tuned for the transfer to the hardware (2026-11-29, `MagLevClosedLoopExperiments/results/controller_tuning/README.md`).** Two structural changes: the integral time is limited as in SIMC, `Ti = min(m / c, 6 lambda)` (pure IMC gave `Ti = m / c` = 0.7 s and a `ki` that depends on the poorly known damping), and the reference velocity is fed forward to the velocity setpoint (no plant parameter). Values: lambda 5 ms (xy, tilt, yaw), 3 ms (z), position loop 4 times slower. z lambda 3 ms instead of 2 ms because a fast integral with 2 ms loses the z loop with 4 cycles of extra delay and current dynamics. Result on 1 s of the E9 mixed trajectory: tracking RMSE x 226 -> 8.7 um, z 67 -> 13.6 um, yaw 209 -> 21 mdeg; a 0.25 kg payload is corrected in 45 ms.
- **Coil limit with lift priority.** Actuation limits each coil to 19000 increments (d first, q gets the rest). The controller uses back-calculation anti-windup (`k_aw = ki / kp`). The tile power derating of MagLevSim is not mirrored.
- **The Kalman filter can use the control input B*u** (`KalmanConfig.control_input`, default False; E2, 2026-11-23). With a `PlantModel` the prediction adds the acceleration of the achieved wrench (F / m + g, (tau - c x F) / I about the centre of mass). Reason: nominally equal to the filter without input at the best Q, but with `enable_current_dynamics=True` the filter without input drives z into a 113 Hz limit cycle (z std 35 um) and the filter with input stays at 4 um. The E2 choice for all later experiments is B*u with the bandwidth rule (factor 5, z factor 2). The default in `config.py` is not changed yet: open point 7. E9 (5 seeds) confirms a small, consistent gain of B*u: pooled tracking x -3.5 um (4-5 seed std), yaw -6 mdeg (about 2 std); a 5 s mixed run shows no drift (below 2 um / 2 mdeg), no yaw branch error and no outlier above the Gaussian max.
- **One sample of delay, and the Hall data lag two commands.** The command of cycle `k` acts in cycle `k + 1`. This is intended and matches the hardware. MagLevSim samples the Hall data before it integrates, so the Hall data of cycle `k` show the motion that the command of cycle `k - 2` drove. `ControlLoop` therefore gives `predict` the achieved wrench of cycle `k - 2` (verified in E2: the input acceleration fits the true acceleration best at lag 2). The oracle in `loop.py` reads the pose after the integration, so it is one sample ahead of the Hall data.
- **Ground truth is for logging only.** The only stage that reads it is `OracleEstimator`, which exists to test the other stages without estimation error.

## Conventions to keep in mind

- Pose at all interfaces: `[x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg]` in the global array frame (origin at the lower-left corner). Estimator internals use the MagLevSim world frame (origin at the array centre) in m and rad. Convert only inside a stage.
- Hall counts: 20000 per tesla, axis order `[By, Bx, Bz]`. The training data of the networks use the same order.
- Hall noise in the closed-loop experiments: 4 counts.
- Yaw has branches. The estimator and the Kalman filter align the yaw to the branch of the prediction. Roll and pitch innovations are wrapped.
- Indentation is 2 spaces, line length 120 (Ruff).
- Commit messages are plain English, one imperative line. No Claude author or co-author line.

## Filter-noise fitting (superseded by E0, scripts removed)

Goal: find out whether an offline fit of Kalman Q and R can replace the bandwidth rule.
Data were in `data/filter_fit/` at commit `579d43c` (two seeds per scenario for the neural estimator, plus four open-loop trajectories and `fit_neural.json`).
Facts from `fit_neural.json`:

- R (measurement std at hover) is about 1.3e-5 m for x and y, 0.9e-5 m for z, and 2.4e-4 to 3.1e-4 rad for the angles.
- The Q fitted on open-loop data differs from the Q fitted on closed-loop data by many orders of magnitude (for example x: 4e-3 open, 1.3e3 closed).
- The true jerk in closed loop is much larger than in open loop (x: 6e3 vs 1e-5). Closed loop moves in steps, so the white-jerk model fits badly.

Interpretation (not verified): the open-loop Q is not usable in closed loop, which agrees with the bandwidth rule.
The tracked decision is still the bandwidth rule. No result from `compare_filter_q.py` was recorded.
E0 in `MagLevClosedLoopExperiments` replaces this work (new shadow-mode data for both estimators, closed-loop check of each Q candidate).

## Open points

1. **Euler angles in MagLevSim.** `rotation_matrix_to_euler` is not the inverse of `euler_to_rotation_matrix`. A local fix exists in the submodule, uncommitted. See `notes/maglevsim_euler_angles.md`. It decides nothing yet: the right convention for the real hardware is not verified.
2. **Coil-field compensation.** Only the pass-through exists. With `coil_field_in_hall=True` the estimators see the coil field and degrade.
3. **Network kinds.** The CPU runtime has the plain MLP only. The TensorRT runtime has MLP, GNN, set transformer and CNN (final seed-42 variants); other variants raise `NotImplementedError`. The Kalman R for GNN, transformer and CNN is not tuned: `NeuralConfig.kalman` holds the log-MLP values.
4. **Real-time budget.** One cycle has 250 us. E4 (2026-11-23): up to 4 extra cycles (1 ms) of Hall-data delay keep the nominal performance, 8 cycles (2 ms) only with the fastest filter, 16 cycles (4 ms) only just do not fall. Measured 2026-11-25 on this PC (median of 2000 calls through the C function, no tensor conversion; Windows, RTX 3070 Ti):

   | Estimator | CPU | GPU | PyTorch CUDA graph (reference) |
   |---|---|---|---|
   | Gauss-Newton, 1 iteration | 2.05 ms (MSVC /O2), 1.5-2.1 ms (GCC -O3) | 114 us (fast field: 87 us); each further iteration about 80-90 us | - |
   | MLP 2048-2048-1024 | 4.6 ms | 104 us (TensorRT) | 102 us |
   | GNN 640x5 | - | 165 us | 210 us |
   | Set transformer 320x5h8 (removed since) | - | 330-370 us | 430 us |
   | CNN 48-...-512 k5 | - | 285 us | 1488 us |

   p99 is 0.3-0.9 ms on this desktop (Windows scheduling and WDDM). Where the GPU time goes (CUDA events, scratch harness): a graph with one empty kernel and a busy-wait costs 8 us; each kernel node about 5 us, each copy node about 13 us (WDDM); hence mapped pinned memory instead of copies. Gauss-Newton per iteration: the field kernel is latency-bound in FP64 (GeForce FP64 rate is 1/64), QR in one warp about 20 us. Tried 2026-11-25 (scratch harness, same input; Jacobian and residual compared value by value): (a) each cuboid evaluation split over two warps by corner parity ({mmm, ppm, pmp, mpp} and {pmm, mpm, mmp, ppp}, each with its own logs and atan terms) and (b) sparse dual numbers (q_x, q_y, q_z each carry one derivative entry) together save 18-25 us per iteration exact and 30 us with fast field; Jacobian differs by at most 2e-10 of 1.6e5 (rounding, FMA contraction), pose step by 2e-14 mm. Adopted. (c) QR with one Gram reduction per column instead of two reductions: 3 us, not adopted. (d) Transformer with per-head projection weights (no slice/transpose layers): no measurable change (3 alternating runs, 342-367 us either way; TensorRT already fuses them), not adopted. The transformer engine has 74 kernels, so on WDDM the kernel-node overhead dominates. The target platform decides a lot: a GPU with full FP64 rate (A100, H100) or Linux/TCC (kernel nodes about 1 us) would change the balance. Not measured on the target.
5. **Grid larger than 1x1.** The stages are written for any M x N grid, and tests cover estimators and actuation. Long closed-loop runs on larger grids are not documented. E3 (2026-11-23) ran one crossing of a tile border on a 1x2 grid at 50 mm/s: with the oracle the tracking error equals the 1x1 run to 0.5 um, and the estimator error is the same near and away from the border. A 1x2 cycle costs about 2.4 times a 1x1 cycle.
6. **Hardware host not decided.** It has an NVIDIA GPU (user, 2026-11-25); model and operating system are not known. The target (for example a TwinCAT 3 C++ module or a separate real-time PC) is not verified. TwinCAT C++ restricts the standard library and exceptions; the stages use `std::vector`, `std::span`, `std::shared_ptr` and throw on invalid set-up. The C++ side cannot read a checkpoint or a config file yet; weights and values come from Python.

7. **Per-axis bandwidth factor and the default filter.** E0 recommends factor 5 for x, y, roll, pitch, yaw and factor 2 for z (both estimators); E2 adds B*u (`control_input=True`). `KalmanConfig.bandwidth_factor` is one scalar, so the z factor needs a per-axis factor (C++ `kalman_config_for_controller`, C function, `native.py`, `config.py`). Not done; the defaults in `config.py` are unchanged. This waits for the decision of the user. The experiments ran with explicit `process_psd` values instead. E4 shows a trade-off: factor 5 also in z (without input) has the largest delay reserve.
8. **Actuation ignores yaw.** `HalbachDqActuation` uses only x, y, z of the pose for the array offsets and the commutation. The loop loses lift between 20 and 30 deg of yaw (E3, also with the oracle). Already at 15 deg the z tracking error is about 42 um. With current dynamics the limit is 7-8 deg, for every controller tuning (controller tuning experiment). This is the main open point for the hardware.
9. **Actuation ripple during motion.** At 50 mm/s the tracking error varies by about 36 um (moving axis) and 27-30 mdeg (roll, pitch) over the position, also with the oracle (E3). Cause not analysed (actuation model or controller).
10. **Position bias of the log MLP.** About 2 um and 1-2 mdeg, repeating over the position (main period about 38 mm in y, near the 40 mm pole pair); in control it becomes a pose error of the same size (E1, E3). Gauss-Newton shows no bias above 0.5 um.
11. **z feed-forward.** The explicit `CascadedPidConfig` uses 12.37 N (MagLevWhiteBox); the IMC gains use m g = 12.135 N of the plant model. A difference is a load for the integrator.
12. **Slow integrators and ramp lag (solved 2026-11-29).** E3 and E8 (1.26 mm lag at 50 mm/s, payload sag with 0.9 s) ran before the SIMC integral time and the velocity feed-forward. Not repeated.
13. **Hall calibration and field-model parameters (E7).** The estimators have no robustness to field-model errors: 1 % remanence gives about 85-90 um of z bias, a sensor height offset goes one to one into z, a per-sensor gain error of 1 % std gives about 54 um (y) and 42 mdeg (roll), a per-sensor position error of 0.05 mm std gives about 37 mdeg (roll). Mass, inertia, centre of mass and current gain do not matter in the tested range. The real system needs a Hall calibration of about 0.1 % in gain and 5-10 um in position, or an estimator that adapts.
14. **Noise reserve (E6).** The loop does not fall up to 32 counts of Hall noise (nominal 4); above about 8 counts the coils reach the limit and the jitter grows faster than the noise. The raw estimator error is about 3 um per count (x, y).
15. **Fast field (GPU Gauss-Newton).** `fast_field=True` evaluates the field once per sensor package and shifts it linearly to the three Hall elements. Noise free it moves the converged pose by at most 0.16 um (z), 0.03 um (x), 0.07 mdeg (yaw); with 4 counts noise the change (0.25 um) is far below the noise error (46 um max). On this GPU it saves only about 10 us, because the field kernel is latency-bound. Default off.
16. **TensorRT engine build at start-up.** Each network builds its engine at construction (2-8 s on this PC). A serialized engine cache is not written; the engine is specific to GPU and TensorRT version.

## Working with this repository as an agent

- Read the file you change and its test first. The test file is short.
- Run the narrowest test first, then the full suite and Ruff.
- After a loop change, run a short hover simulation and report the per-axis error against ground truth (`run.py` does this).
- Never edit the reference repositories. Never commit in `external/MagLevSim`.
- Update `architecture.md` when an interface or a component changes. Update this page when a decision, a result, or an open point changes.
