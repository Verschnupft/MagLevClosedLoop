# Experiments on the real system

The APM4330 on one tile, controlled by `libmaglevctl.so` from TwinCAT. Each experiment names its config: an estimator
config (`configs/apm4330.ini` = template, `configs/thesis/*.ini`) plus the sections given below. Trajectories are in
`trajectories/` (`[sequence] name = program`, `program = ../../trajectories/<file>` from `configs/thesis/`); their
limits are the Beckhoff TF5430 default dynamics (`[motion]`), yaw stays 0. For every run with a trajectory set
`[safety] max_error_mm = 2`. Record the info area (`pos`, `setpos`) of every cycle.

| | Experiment | Config | Result |
|---|---|---|---|
| E1 | **Hand test.** Controller off, move and tilt the mover by hand over the tile. The pose must be plausible and continuous. | `[sequence] name = passive`, every estimator | pose traces |
| E2 | **Hold.** Mover lying, coils off, 60 s; then hovering (T1 with a 60 s hold). | `passive`; `trajectories/t1_lift_hold_land.txt` | noise and bias per estimator; Kalman R from the lying data |
| E3 | **Cycle time.** `make bench` and `sh tools/hw_info.sh` on the workstation. | all configs | mean, p99, max per config; hardware for the thesis |
| E4 | **Lift, hold, land (T1).** | every estimator that fits into 250 µs, PID | tracking error, landing |
| E5 | **Single axes (T2).** x, y ±20 mm, z 2.5 → 5.5 mm, roll and pitch ±1°. | GN, KF-GN, Log-MLP, KF-Log-MLP; PID | tracking error per axis |
| E6 | **Combined motion (T3).** All axes at once. | as E5, also `[control] feedforward = 1` | tracking error, feed-forward effect |
| E7 | **Edges (T4).** 50 mm from the tile centre (mover overhangs by 12.5 mm). | as E5 | estimation error near the edge (stress test) |
| E8 | **IMC vs. PID.** T2 and T3 with both controllers. | GN, KF-GN; `[controller] name = imc` | tracking error per controller |
| E9 | **Robustness.** Start from several positions (also on the tile edge); payload on the mover; compensation: noise while hovering vs. lying. | KF-GN, KF-Log-MLP | start success, offset, noise |
