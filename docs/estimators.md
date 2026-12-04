# Estimators

The estimators of the thesis (names as there) and how this repository builds them. An estimator is a pose estimator
plus a motion filter; `ClosedLoopConfig.estimator` selects one by its key (`config.ESTIMATORS`), no other combinations.
Single-frame estimators use the low-pass difference filter: the pose stays the raw estimate, the filter only supplies
the velocity the controller needs, and the next estimate starts from the previous one. `KF-` estimators use the Kalman
filter: smoothed pose, and Gauss-Newton starts from the filter prediction.

| Thesis name | Key | Pose estimator | Motion filter | Status |
|---|---|---|---|---|
| Gauss-Newton-Center | - | Gauss-Newton, field at the sensor package centre | low-pass | not planned (decision 2026-12-04) |
| Gauss-Newton-Offsets | `gauss_newton_offsets` | Gauss-Newton, field at each Hall element, 1 iteration (CPU or CUDA) | low-pass | done |
| Log-MLP | `log_mlp` | `checkpoints/logmlp_seed42.pt` (CPU or TensorRT) | low-pass | done |
| Log-GNN | `log_gnn` | `checkpoints/loggnn_seed42.pt` (TensorRT only) | low-pass | done |
| Log-Transformer-S | `log_transformer_s` | `checkpoints/logtransformer_s_seed42.pt` (TensorRT only) | low-pass | done |
| KF-Gauss-Newton-Offsets | `kf_gauss_newton_offsets` (default) | as Gauss-Newton-Offsets | Kalman, constant R | done |
| KF-Log-MLP | `kf_log_mlp` | as Log-MLP | Kalman, constant R | done |
| KF-Log-GNN | `kf_log_gnn` | as Log-GNN | Kalman, constant R | done |
| KF-Log-Transformer-S | `kf_log_transformer_s` | as Log-Transformer-S | Kalman, constant R | done |
| KF-Log-MLP-Cov | - | as Log-MLP plus covariance head | Kalman, pose-dependent R | not planned for now (decision 2026-12-04) |

Thesis chapters: Model-Based Pose Estimation (Gauss-Newton), Single Frame Neural Pose Estimation (Log-), Temporal
Filtering of Pose Estimates (KF-).

Not a thesis estimator: `oracle` (simulator ground truth with the Kalman filter and the Gauss-Newton R) for reference
runs. It needs the simulator, so a parameter file for the hardware cannot use it. `checkpoints/logcnn_seed42.pt`
(Log-CNN, only in a draft note of the thesis) has no key.

Differences to the thesis:

- **Low-pass filter:** not in the thesis. The single-frame estimators there output no velocity; the cascade needs one.
  Cutoff = 5 x velocity-loop bandwidth on every axis (`LowPassConfig`).
- **Kalman Q:** from the controller bandwidth (`KalmanConfig.bandwidth_factor`, 5 and 2 for z), not the fit on the tuning dataset; the
  open-loop Q lags too much in the loop. R is the chapter-8 fit of each pose estimator (`Estimator.fit`).
- **B u** in the Kalman prediction: default on (`KalmanConfig.control_input`); the thesis filter has u = 0.
