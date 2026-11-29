# Experiment plan: estimators and Kalman filters in the closed-loop simulation

Hand-over brief for an agent that runs the experiments. Status: 2026-11-22.
Read [../AGENTS.md](../AGENTS.md), [project_knowledge.md](project_knowledge.md) and [architecture.md](architecture.md) first.

## Why

The real system has no measurement device that gives the ground truth accurately enough.
On the hardware the thesis can only say "works" or "does not work".
The closed-loop simulation has the ground truth. It must give the quantitative results: accuracy, reserves, limits.

## Scope

- Estimators: Gauss-Newton (`gauss_newton`) and log MLP (`neural`, `checkpoints/logmlp_seed42.pt`). Each with its Kalman filter.
- Reference runs: `oracle` estimator (no estimation error) for an upper bound.
- Not in scope: log GNN, log transformer (not ported to C++; a later shadow-mode replay is possible), real hardware.
- **Never use the coil field in the Hall data.** `coil_field_in_hall` stays `False` in every run. The coil field is not modelled well enough in MagLevSim. Every script asserts this.

## Set-up (decided 2026-11-22)

- Scripts, data and results live in a new sibling repository `master-thesis/MagLevClosedLoopExperiments`.
  The user creates the folder and starts the chat there, with `MagLevClosedLoop` as an additional directory.
  It gets its own short `AGENTS.md` (same style rules: English, 2 spaces, venv only, seeds, no coil field).
- It uses `maglevclosedloop` as an editable path dependency (`../MagLevClosedLoop`), and the same Python and PyTorch index as `MagLevClosedLoop/pyproject.toml`.
- Control logic that the hardware would also need (the B*u filter in E2) goes into `MagLevClosedLoop/cpp` with tests, C function, `native.py`, and an update of `architecture.md`.
- Test signals (ramps, sine sweeps, constant velocity) and plant-side effects (measurement delay, perturbed simulator parameters) live in the experiments repository.
  `ClosedLoop` takes the simulator and the stages separately, and `loop.reference` only needs `pose_mmdeg(time_s)`, so no change in `MagLevClosedLoop` is necessary for these.
- `MagLevPoseEstimation` is read-only. Read its data and results; never write there.
- Old scripts to start from: `git show 579d43c:scripts/<name>` in `MagLevClosedLoop` (`generate_filter_dataset.py`, `generate_open_loop_dataset.py`, `fit_filter_noise.py`, `compare_filter_q.py`).

## Common rules for all experiments

- Hall noise 4 counts unless the experiment varies it. Fixed seeds; separate seeds for fitting and for testing.
- One result JSON per run under `results/<experiment>/`, with the full `ClosedLoopConfig` (`dataclasses.asdict`), the seed, the git commit of both repositories, and the run time.
- Report per axis in um and mdeg: mean (bias), RMSE, p95, p99, max, and the count of cycles with xy or z error > 0.1 mm.
  Three errors: estimator (`estimated_pose - measured_pose`), filter (`filtered_pose - measured_pose`), tracking (`measured_pose - reference`).
  Also: stability (yes/no, time to failure), peak coil command and the fraction of cycles at `coil_limit_incr`, yaw branch errors (jumps of 90 deg).
- Skip the start transient (first 200 cycles = 50 ms) in all statistics, and say so.
- Run time: the simulator takes about 50 ms per cycle on CUDA (1 s simulated = about 200 s). Estimate the cost before a sweep. Run long jobs in the background.
- After each experiment: one short Markdown report in `results/<experiment>/README.md` (tables, commands, seeds, answer to the question).
  Update `MagLevClosedLoop/docs/project_knowledge.md` when a decision or open point changes.

### Scenarios

Reuse the five scenarios of `generate_filter_dataset.py` (`hover`, `xy_small`, `xy_large`, `z_tilt`, `yaw_mixed`, piecewise constant steps).
Add smooth scenarios (ramp and sine in xy and yaw), because a white-jerk model fits step references badly (see project_knowledge, filter-noise fitting).
Every scenario stays on one 1x1 tile, except where an experiment says otherwise.

## E0 - Determine Q for the closed loop (first, all later experiments depend on it)

Is Q mandatory? The loop already runs with Q from the bandwidth rule (`bandwidth_factor = 5`, `cpp/src/filtering/bandwidth.cpp`).
The open-loop Q of the Kalman chapter is not usable: with the oracle estimator and that Q, the mover falls.
So a closed-loop Q exists, but it is a rule, not a fit. For comparison with the Kalman chapter, a data-based Q is necessary.

Existing data (commit `579d43c`, `data/filter_fit/`): only the log MLP, two seeds per scenario, plus four open-loop trajectories and `fit_neural.json`.
Limits: no Gauss-Newton data; the runs were recorded with the bandwidth-rule filter in the loop, so the fit depends on that filter; no result of `compare_filter_q.py` was recorded.
Decision: record new data for both estimators. The old data can serve as a cross-check.

Steps:
1. **Shadow-mode data.** Run the loop with the `oracle` estimator in control. Run each estimator and its filter on the same Hall frames, without feedback. This removes the dependence of the data on the filter.
   Simplest way: run the oracle loop, store the Hall frames, then replay them through each estimator and filter.
2. **Fit Q** per estimator, per filter variant (CA model), per axis group (xy, z, tilt, yaw), in three ways:
   (a) against the truth, (b) from the innovations only (truth-free: this method is the one that also works on the hardware), (c) the bandwidth rule with factors 1, 2, 5, 10, 20.
   R stays the measured value per estimator at hover; report it.
3. **Check in the loop.** Run each Q candidate in the closed loop on the test seeds. Same scenarios, same seed, only Q differs.
4. **Pareto plot** per estimator: estimation noise (filter error RMSE) versus tracking error, with phase lag at the velocity-loop crossover.
5. **Diagnostics:** NIS mean (target 1 per axis for a scalar measurement), innovation autocorrelation at lags 1 to 32. Positive autocorrelation shows a too small Q.

Answer: Which Q per estimator? Does the truth-free fit find a usable Q? How far is it from the open-loop Q (orders of magnitude per axis)?

## E1 - Estimator error: closed loop versus open loop

Question: does a single-frame estimator behave in the closed loop as on the open-loop data sets?

1. Run the C++ estimators of this repository on the open-loop sets of `MagLevPoseEstimation`
   (`data/comparison_seed20261023/motion`, `data/filter_tuning_seed20261029/motion`; 4 counts noise added as in `generate_open_loop_dataset.py`).
   First reproduce the open-loop reference: log MLP raw x RMSE 13.3 um, filtered 4.9 um (mean of 3 seeds; this repository has only seed 42, so expect a small difference and report it).
   For Gauss-Newton compare with `outputs/experiments/cache/filter_tuning/filter_tuning_seed20261029.json` (`cpp_parallel_taylor_1_element_offsets`).
2. Run both estimators in the closed loop on all scenarios (with the Q from E0).
3. Separate two effects: the prior (open loop uses the previous true pose, closed loop uses the filter) and the data distribution (pose range, velocity, acceleration).
   Do this with a second open-loop run where the prior comes from the filter.
4. Compare the visited state ranges: histograms of z, tilt, velocity and acceleration in open loop versus closed loop. Mark states outside the training range of the network.

Note for the report: in the closed loop the mover follows the estimate. A static estimator bias becomes a position error against the truth one to one. The filter cannot remove it.

## E2 - Kalman filter with and without the control input B*u

Question: does the known control input in the prediction reduce lag and Q?

C++ change in `MagLevClosedLoop` (design before coding, then tests):
- `MotionFilter::predict` gets the wrench that acts during the coming interval. That is the achieved wrench of the previous cycle (`ControlLoop::achieved_wrench_`), because the command of cycle k acts in cycle k+1.
- Acceleration: `a = (F - m g e_z) / m` for x, y, z; angular acceleration from the torque and the inertia (`PlantModel`).
  Verify before coding: the frame of the controller wrench (global or mover), the z feed-forward `wrench_offset` 12.37 N against `m g` (1.237 kg x 9.81 = 12.13 N), and whether the torques refer to the centre of mass (`com_offset_local_m` in MagLevSim).
- The existing filter without input stays available, so both variants run with the same code.
- Unknown parts (linear damping of the simulator, the actuation model error) stay in Q. Fit Q again with the E0 procedure for this variant.

Compare with and without B*u, for both estimators: filter error, phase lag, tracking error, the fitted Q (expected: much smaller), NIS.
Also run once with `enable_current_dynamics=True` in the simulator (3 cycles current delay, `tau_cl_s`, `tau_eddy_s`): the input then acts later than the filter assumes.

## E3 - Bias map

Question: does the estimator error depend on the position (pole pair 40 mm, sensor grid, tile border)?

1. Slow constant-velocity runs (oracle in control, estimators in shadow mode): x and y over at least two pole pairs, yaw over 90 deg.
   Bin the estimator error against the position. Report the bias amplitude and its main spatial period.
2. The same at two or three speeds: the bias becomes a disturbance with frequency v / lambda. Check that the error spectrum shows this line.
3. Then with each estimator in control: is the tracking error against the truth equal to the bias from step 1?
4. Tile border: a 2x1 grid, a crossing of the border (also open point 5). Only after the 1x1 runs; report the run time first.

## E4 - Latency reserve

Question: how much delay does the loop tolerate? This gives a requirement for the real-time hardware (Gauss-Newton 2.1 ms, MLP 4.6 ms per estimate on this PC, open point 4).

- Delay the Hall frames by d = 0, 1, 2, 4, 8, 16, 20 extra cycles (plant side, in the experiments repository).
- For each d: stable or not, tracking error, peak coil command. Report the largest stable d per estimator and filter variant (with and without B*u, with the E0 Q and with the bandwidth rule).
- Repeat the largest stable cases with `enable_current_dynamics=True`.

## E5 - Frequency response of the loop

Question: what bandwidth and sensitivity peak does the loop have with each estimator, compared with the oracle?

- Sine on the reference, one axis at a time (x, z, roll, yaw), small amplitude (to stay linear and below the coil limit), at about 8 to 10 logarithmically spaced frequencies from 1 Hz to about 200 Hz. Run several periods after the transient settles.
- Compute T(jw) from reference to true pose, by a fit of the sine at the excitation frequency. If the simulator allows an external force, also S(jw) from a force disturbance (verify first; otherwise skip and say so).
- Also compute the filter transfer from true pose to filtered pose (in shadow mode). This is the "bandwidth" that matters for a single-frame estimator with a filter.
- Report -3 dB bandwidth, peak of |T|, and phase at the crossover. Compare oracle, Gauss-Newton and MLP.

## E6 - Noise sweep

Hall noise 0, 2, 4, 8 counts (and the first unstable value, if any). Report pose jitter against the truth, RMS coil command, and R per estimator.
Answer: how much noise reserve does the loop have?

## E7 - Model mismatch (the main threat to validity of a simulation study)

Gauss-Newton probably uses the same cuboid field model and sensor positions as MagLevSim (not verified: check `cpp/src/estimation/hall_field_model.cpp` against MagLevSim).
The network is trained on data of the same simulator. So the simulation results are an upper bound.

- Build the stages from the nominal `SimConfig`, but the simulator from a perturbed one. Fields that exist in `SimConfig`: `magnet_strength_t`, `sensor_z_m`, `mover_mass`, `inertia_diag`, `com_offset_local_m`, `current_gain`.
- One parameter at a time, small steps (for example remanence +-1, 2, 5 %; sensor z +-0.1, 0.2, 0.5 mm; mass +-5, 10 %). Then a few combined cases.
- Sensor position offsets per sensor and sensor gain errors are not in `SimConfig`. Add them as a Hall-data distortion in the experiments repository if this is possible without a change in MagLevSim. Never edit `external/MagLevSim`.
- Report the estimator bias and the tracking error per case, and the stability limit.

## E8 - Disturbances and load

Mass step (payload) and, if the simulator supports it, a force pulse. Report the recovery time, the peak error, and saturation.
If a mass change during a run is not possible, run with a different constant mass and report the steady-state error and the transient after the start.

## E9 - Statistics and long runs

- Repeat the main cases of E1 and E2 over at least 5 seeds. Report mean and spread.
- One long run (several seconds) per estimator with a mixed trajectory: drift, yaw branch errors, rare outliers (p99.9, max).

## Thesis follow-up (planned 2026-11-29, after E9)

Goal: one closed-loop experiment for thesis section 9.2 (pose estimation focus). Scope now includes all thesis networks
(log MLP, log GNN 640x5, log Transformer-S 320x2h8, log CNN; checkpoints `checkpoints/log*_seed42.pt`, TensorRT, so
`TENSORRT_ROOT` must be set) plus Gauss-Newton and the oracle. Filter: final E2 choice (`common.final_kalman_changes`).
Order: R -> T -> D3 -> D1, D2. Ask the user before multi-hour runs; commit the experiments repository first (no commit yet).

### R - Measurement noise R per estimator (user decision: R is fitted per estimator)

- Done once: `experiments/r_fit.py` -> `results/r_fit/r_fit.json`. Same method as E0 (std of estimate - truth at hover,
  shadow replay of `data/e0/oracle_hover_seed<k>.npz`). GN and MLP reproduce E0 exactly. GNN and Transformer-S have
  15-20 % larger R in x/y than the MLP values they used so far (Transformer-S yaw +29 %); Transformer-S has a hover x bias
  of about 6 um.
- Decided (user, 2026-11-29): R per estimator from the chapter-8 fit. Done: `experiments/thesis_r.py` ->
  `results/thesis_r/measurement_std.json`; use `common.with_thesis_kalman(config, method)` (B u, rule factor 5 / z 2,
  Q from the rule with this R and the current controller). Oracle uses `gauss_newton`.
- The controller default changed after E9 (`results/controller_tuning`, `robust`) and is still being changed.
  **All results up to 2026-11-29 are outdated** (old controller; see `MagLevClosedLoopExperiments/PROTOCOL.md`,
  "Controller baseline"). Do not quote them as thesis numbers or use them as a baseline. Run T and D only after the
  user has frozen the controller, into new result folders; check with `python -m experiments.stale`.

### T - Tracking with all estimators (rerun of `experiments/tracking.py`)

- The existing transformer row used the removed 320x5 model (`logtransformer_seed42.pt`); switch to
  `logtransformer_s_seed42.pt`. Use the R of step R per estimator. 3 seeds instead of 1 (E9: estimator RMSE seed spread
  0.2-0.7 um, the same size as some network differences).
- Add the metric "true pose - true pose of the oracle run" (same seed and reference, as in E0): plain tracking error is
  dominated by the controller and does not separate the estimators. Keep estimator and filter error.
- Cost: 6 estimators x 3 seeds, about 30 min per run, 3 in parallel: about 3 h.

### D - Sensor-window switching (discontinuity of the learned function) in the closed loop

Thesis section 7.6 shows jumps of the network error at window changes (noise free, window from the true previous pose,
max 3-7 um / 1-6 mdeg, below the CRLB) and claims they do not disturb the controller. D tests this claim.
Difference to 7.6: in `ControlLoop` the window comes from the filtered prior, without hysteresis
(`cpp/src/plant.cpp`, `SensorWindow::select`), so with noise the window can chatter near a boundary.

- Geometry: windows move in 24 mm steps (a + b even). On a 1x2 grid at y = 120 mm the window changes at x = 144, 192,
  240, 288, 336 mm (x = 240 mm is also the tile border). Use x = 192 mm for a pure window change. Check the boundaries
  with the C++ selection (or `SensorWindow` through a test-side recomputation) before running.
- Window index per cycle is not logged: recompute it offline from the filtered prior with the same rule.
- **D3 (first, cheap):** shadow mode. Record oracle-controlled 1x2 runs noise free (Hall frames), replay through all
  networks and GN with 0 and 4 counts noise added offline (same noise for all). Per window change: jump of the raw
  error (compare with table 7.5), first-frame change and ramp of the filtered error versus the filter noise std.
- **D1 ramp:** closed loop, 1x2 grid, x 150 -> 330 mm at 40 mm/s (3 window changes incl. the tile border), y = 120 mm,
  all estimators + oracle, 4 counts. Around each change (+-50 ms): raw / filtered / true-pose step, deviation from the
  oracle run, coil command peak. GN is the control without jumps. Note E3: actuation ripple at speed (about 36 um at
  50 mm/s) also exists with the oracle; compare against the oracle run, not against zero.
- **D2 hover on a boundary:** 1 s hover at x = 192 mm (boundary) and at x = 168 mm (window centre), 1x2 grid.
  Switch rate, true-pose jitter and mean. Hypothesis: chatter acts as dithering, the filter averages the two biases.
- Cost: a 1x2 cycle is about 2.4 x a 1x1 cycle (about 130 ms). D1 about 40 min per run, D2 about 9 min per run;
  together about 2.5-3 h with 3 in parallel. D3 replay takes minutes.
- Thesis use: T plus D1/D2 as the quantitative answer to the open claim at the end of section 7.6.

## Order

E0 -> E1 -> E2 (with C++ change) -> E3 -> E4 -> E5 -> E6 -> E7 -> E8 -> E9.
Stop and report when a result blocks the next experiment (for example, an unstable loop in E0 with a fitted Q).
Later experiments use the filter variant and Q chosen after E2. Say which one in each report.

## Not verified when this plan was written

- That Gauss-Newton and MagLevSim use the same field model.
- The frame of the controller wrench and the meaning of the 12.37 N z offset.
- Whether MagLevSim accepts an external force on the mover.
- The run time on larger grids.
