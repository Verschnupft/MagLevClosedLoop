"""Configuration. `ClosedLoopConfig` is the single entry point; `factory.py` distributes its values to the stages.

The stages are C++ (`cpp/`); their parameter structs are in `cpp/include/maglevcontrol/config.hpp`.
"""

import math
from dataclasses import dataclass, field

from maglevsim.config import GridConfig, SimConfig

Pose = tuple[float, float, float, float, float, float]
Axes = tuple[float, float, float, float, float, float]  # x, y, z, roll, pitch, yaw


@dataclass(frozen=True)
class KalmanConfig:
  """Linear Kalman filter on the estimated pose, as `kf_ca_const_*` in MagLevPoseEstimation (`filtering/ekf.py`).

  SI units per axis (m or rad). Defaults: tuned for `cpp_parallel_taylor_1_element_offsets` on
  `data/filter_tuning_seed20261029/motion` with 4 counts Hall noise
  (`outputs/experiments/cache/filter_tuning/filter_tuning_seed20261029.json`).
  """

  # True: the prediction adds the acceleration of the achieved wrench (B u, plant model); the acceleration state and Q
  # then model only the unknown part. False: no input model.
  control_input: bool = False
  # Q from the controller (cpp/src/filtering/bandwidth.cpp): filter bandwidth = factor x velocity-loop bandwidth.
  # None uses process_psd below, which is tuned for open-loop estimation and lags too much in the closed loop.
  bandwidth_factor: float | None = 5.0
  process_psd: Axes = (0.0031622776601683794,) * 2 + (3.16227766016838e-05,) + (0.00963284861489642,) * 2 + (2.46740110027234,)
  measurement_std: Axes = (
    1.1056229422976008e-05, 1.101094220165291e-05, 7.978981556683469e-06,
    0.00022124804641882796, 0.0002189659578039589, 0.00026183501017451225,
  )
  initial_rate_std: Axes = (0.1, 0.1, 0.005, math.radians(5.0), math.radians(5.0), math.radians(90.0))
  initial_acceleration_std: Axes = (0.2, 0.2, 0.02, math.radians(20.0), math.radians(20.0), math.radians(180.0))


@dataclass(frozen=True)
class LowPassConfig:
  """Motion filter without pose smoothing (C++ `LowPassDifferenceFilter`): the estimate passes through, the velocity is
  the low-pass-filtered backward difference, and the estimator starts from the previous estimate (no motion model).

  Cutoff per axis = `bandwidth_factor` x velocity-loop bandwidth (cpp/src/filtering/bandwidth.cpp), as for the Kalman Q.
  """

  bandwidth_factor: float = 5.0


@dataclass(frozen=True)
class GaussNewtonConfig:
  max_iterations: int = 1  # 1: one first-order step per cycle, as cpp_parallel_taylor_1 in MagLevPoseEstimation
  step_tolerance: float = 1e-10  # norm of the pose update in m and rad; ends the iteration early
  device: str = "cpu"  # "cpu" or "cuda" (GPU, needs the CUDA build: environment variable TENSORRT_ROOT)
  # CUDA only, an approximation: the field at each sensor package centre, shifted linearly to the Hall elements.
  fast_field: bool = False
  kalman: KalmanConfig = field(default_factory=KalmanConfig)


@dataclass(frozen=True)
class NeuralConfig:
  # Relative to the repository root, or absolute. Also in checkpoints/: loggnn, logtransformer_s, logcnn (TensorRT only).
  checkpoint_path: str = "checkpoints/logmlp_seed42.pt"
  runtime: str = "cpu"  # "cpu" (C++ MLP) or "tensorrt" (GPU, all network kinds; needs the CUDA build)
  # Tuned for kf_ca_const_singleframe_log_mlp_700k, same tuning run as the KalmanConfig defaults.
  kalman: KalmanConfig = field(default_factory=lambda: KalmanConfig(
    process_psd=(0.0031622776601683794,) * 2 + (3.1622776601683795e-05,) + (0.009632848614896418,) * 2 + (2.4674011002723395,),
    measurement_std=(
      1.2666369508505687e-05, 1.2598174756307578e-05, 8.371159495135733e-06,
      0.00023530468227360503, 0.00023252118927479657, 0.00030102620063297424,
    ),
  ))


@dataclass(frozen=True)
class CascadedPidConfig:
  """Gains of the cascade (position P loop around a velocity PI loop per axis); `imc_cascade_gains` computes them."""

  position_kp_per_s: Axes
  velocity_kp: Axes
  velocity_ki: Axes
  wrench_offset: Axes  # gravity feed-forward on Fz


@dataclass(frozen=True)
class ImcTuningConfig:
  """IMC design of the cascade (cpp/src/control/imc.cpp): closed velocity loop 1 / (lambda s + 1) per axis.

  The position loop is `position_to_velocity_ratio` times slower (MagLevWhiteBox: 25 ms / 5 ms).
  """

  # MagLevClosedLoopExperiments `controller_tuning` (candidate "robust"): margins for extra delay and current dynamics.
  lambda_velocity_s: Axes = (5e-3, 5e-3, 3e-3, 5e-3, 5e-3, 5e-3)
  position_to_velocity_ratio: float = 4.0
  # Integral time Ti = min(m / c, ratio * lambda) (SIMC); math.inf: pure IMC, Ti = m / c.
  integral_time_to_lambda_ratio: float = 6.0


@dataclass(frozen=True)
class MotionProfileConfig:
  """Limits of the point-to-point setpoint generator (PLCopen MC_MoveAbsolute inputs). Untuned starting values."""

  max_velocity_mmdeg_per_s: Axes = (100.0, 100.0, 10.0, 10.0, 10.0, 30.0)
  acceleration_mmdeg_per_s2: Axes = (1000.0, 1000.0, 200.0, 200.0, 200.0, 300.0)
  deceleration_mmdeg_per_s2: Axes = (1000.0, 1000.0, 200.0, 200.0, 200.0, 300.0)


@dataclass(frozen=True)
class HalbachActuationConfig:
  """Wrench to d/q/phi via the four Halbach arrays. Values from MagLevWhiteBox."""

  halbach_offset_large_mm: float = 40.0
  halbach_offset_small_mm: float = 20.0
  halbach_dims_mm: tuple[float, float] = (40.0, 80.0)  # width, length
  coil_dims_mm: tuple[float, float] = (40.0, 120.0)  # width, length
  pole_pair_length_mm: float = 40.0
  coil_ref_offset_mm: float = 20.0
  phi_offset_rad: tuple[float, float] = (-2 / 3 * math.pi, -5 / 3 * math.pi)  # x-coils, y-coils
  force_k_xy_N_per_incr: float = -0.001  # lateral force per q increment
  force_k_z_poly: tuple[float, float, float] = (37.0470 / 4, -0.8496 / 4, 0.0067 / 4)  # k_z(z_m) in N/incr


@dataclass(frozen=True)
class PlausibilityConfig:
  """Checks of each estimate in the C++ `ControlLoop` (cpp/src/control_loop.cpp). Untuned starting values.

  A failed check rejects the estimate: the loop runs on the filter prediction; after `max_rejected_cycles` rejections
  in a row it stops with a zero command until reset.
  """

  max_hall_counts: float = 30000.0  # 1.5 T; above: saturated or broken Hall data
  xy_margin_mm: float = 0.0  # allowed x and y: the tile grid plus this margin
  z_range_mm: tuple[float, float] = (-0.5, 10.0)  # z = 0: mover lies on the stator
  max_tilt_deg: float = 10.0  # |roll|, |pitch|
  max_innovation: Axes = (2.0, 2.0, 2.0, 2.0, 2.0, 5.0)  # |estimate - filter prediction|, mm and deg
  max_rejected_cycles: int = 20  # 5 ms at 4 kHz


@dataclass(frozen=True)
class ClosedLoopConfig:
  grid_rows: int = 1
  grid_cols: int = 1
  initial_pose_mmdeg: Pose = (120.0, 120.0, 4.0, 0.0, 0.0, 0.0)  # simulator start and estimator initial guess
  reference_schedule: tuple[tuple[float, Pose], ...] = (  # (start time in s, pose), piecewise constant
    (0.0, (120.0, 120.0, 4.0, 0.0, 0.0, 0.0)),
    (0.05, (122.0, 120.0, 4.0, 0.0, 0.0, 0.0)),
  )
  # Set: each schedule entry is a target that `move_to` of a trapezoidal motion profile starts at its time.
  motion_profile: MotionProfileConfig | None = None
  duration_s: float = 0.1
  estimator: str = "gauss_newton"  # "gauss_newton", "neural", or "oracle" (simulator ground truth)
  motion_filter: str = "kalman"  # "kalman" (smoothed pose) or "low_pass" (estimate unchanged, see LowPassConfig)
  sensor_noise_std_counts: float = 4.0
  coil_field_in_hall: bool = False  # False: Hall data hold only the mover field (forces are unchanged)
  device: str | None = None  # simulator device; None picks CUDA when available
  seed: int = 0

  gauss_newton: GaussNewtonConfig = field(default_factory=GaussNewtonConfig)
  neural: NeuralConfig = field(default_factory=NeuralConfig)
  low_pass: LowPassConfig = field(default_factory=LowPassConfig)
  controller_tuning: ImcTuningConfig = field(default_factory=ImcTuningConfig)
  actuation: HalbachActuationConfig = field(default_factory=HalbachActuationConfig)
  plausibility: PlausibilityConfig = field(default_factory=PlausibilityConfig)

  def plant(self) -> SimConfig:
    return SimConfig(
      grid=GridConfig(rows=self.grid_rows, cols=self.grid_cols),
      sensor_noise_std=self.sensor_noise_std_counts,
      scaling_const_stator=SimConfig.scaling_const_stator if self.coil_field_in_hall else 0.0,  # coil field in Hall data only
      device=self.device,
      default_hover_pose_mmdeg=self.initial_pose_mmdeg,
    )
