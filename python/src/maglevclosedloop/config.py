"""Configuration. `ClosedLoopConfig` is the single entry point; `factory.py` distributes its values to the stages.

The stages are C++ (`cpp/`); their parameter structs are in `cpp/include/maglevcontrol/config.hpp`.
"""

import math
from dataclasses import dataclass, field, replace
from typing import NamedTuple

from maglevsim.config import GridConfig, SimConfig

Pose = tuple[float, float, float, float, float, float]
Axes = tuple[float, float, float, float, float, float]  # x, y, z, roll, pitch, yaw


class FilterFit(NamedTuple):
  """Kalman fit of thesis chapter 8 for one pose estimator, SI units per axis (m or rad).

  Source: MagLevPoseEstimation `outputs/experiments/cache/filter_tuning/filter_tuning_seed20261029_g45.json`
  (`kf_ca_const_*`, fitted on `data/filter_tuning_seed20261029/motion` with 4 counts Hall noise).
  """

  process_psd: Axes  # open-loop Q; the loop uses it only with `KalmanConfig.bandwidth_factor = None`
  measurement_std: Axes  # R


@dataclass(frozen=True)
class KalmanConfig:
  """Linear Kalman filter on the estimated pose, as `kf_ca_const_*` in MagLevPoseEstimation (`filtering/ekf.py`).

  SI units per axis (m or rad). `process_psd` and `measurement_std` None: the chapter-8 fit of the pose estimator
  (`Estimator.fit`, filled in by `ClosedLoopConfig.kalman`).
  """

  # True: the prediction adds the acceleration of the achieved wrench (B u, plant model); the acceleration state and Q
  # then model only the unknown part. False: no input model (the thesis filter, u = 0).
  control_input: bool = True
  # Q from the controller (cpp/src/filtering/bandwidth.cpp): filter bandwidth = factor x velocity-loop bandwidth, per
  # axis; z 2 (E0). None uses process_psd, the open-loop fit, which lags too much in the loop.
  bandwidth_factor: Axes | None = (5.0, 5.0, 2.0, 5.0, 5.0, 5.0)
  process_psd: Axes | None = None
  measurement_std: Axes | None = None
  initial_rate_std: Axes = (0.1, 0.1, 0.005, math.radians(5.0), math.radians(5.0), math.radians(90.0))
  initial_acceleration_std: Axes = (0.2, 0.2, 0.02, math.radians(20.0), math.radians(20.0), math.radians(180.0))

  def with_fit(self, fit: FilterFit) -> "KalmanConfig":
    """This config with the values left at None taken from `fit`."""
    return replace(self, **{name: getattr(fit, name) for name in FilterFit._fields if getattr(self, name) is None})


@dataclass(frozen=True)
class LowPassConfig:
  """Motion filter without pose smoothing (C++ `LowPassDifferenceFilter`): the estimate passes through, the velocity is
  the low-pass-filtered backward difference, and the estimator starts from the previous estimate (no motion model).

  Cutoff per axis = `bandwidth_factor` x velocity-loop bandwidth (cpp/src/filtering/bandwidth.cpp), as for the Kalman Q.
  """

  bandwidth_factor: Axes = (5.0,) * 6


@dataclass(frozen=True)
class GaussNewtonConfig:
  max_iterations: int = 1  # 1: one first-order step per cycle, as cpp_parallel_taylor_1 in MagLevPoseEstimation
  step_tolerance: float = 1e-10  # norm of the pose update in m and rad; ends the iteration early
  device: str = "cpu"  # "cpu" or "cuda" (GPU, needs the CUDA build: environment variable TENSORRT_ROOT)
  # CUDA only, an approximation: the field at each sensor package centre, shifted linearly to the Hall elements.
  fast_field: bool = False
  kalman: KalmanConfig = field(default_factory=KalmanConfig)  # for the kalman motion filter (KF- estimators)


@dataclass(frozen=True)
class NeuralConfig:
  runtime: str = "cpu"  # "cpu" (C++ MLP only) or "tensorrt" (GPU, all network kinds; needs the CUDA build)
  kalman: KalmanConfig = field(default_factory=KalmanConfig)  # for the kalman motion filter (KF- estimators)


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


# Chapter-8 fits (`FilterFit`): cache keys kf_ca_const_cpp_parallel_taylor_1_element_offsets and
# kf_ca_const_singleframe_log_{mlp,gnn,small_transformer}_700k (700k: tuning-set size; final seed-42 checkpoints).
GAUSS_NEWTON_OFFSETS_FIT = FilterFit(
  process_psd=(0.0031622776601683794,) * 2 + (3.1622776601683795e-05,) + (0.009632848614896418,) * 2 + (2.4674011002723395,),
  measurement_std=(
    1.1012679246498519e-05, 1.1003965771931926e-05, 7.976185222884391e-06,
    0.00021775271133421832, 0.0002213930308110895, 0.0002608739176637421,
  ),
)
LOG_MLP_FIT = FilterFit(
  process_psd=(0.0031622776601683794,) * 2 + (3.1622776601683795e-05,) + (0.03046174197867086,) * 2 + (0.7802607378066098,),
  measurement_std=(
    1.2809336297729162e-05, 1.2568986629069926e-05, 8.376276762241616e-06,
    0.00023147194975340095, 0.0002346271997643308, 0.0002992025993720792,
  ),
)
LOG_GNN_FIT = FilterFit(
  process_psd=(0.0031622776601683794,) * 2 + (3.1622776601683795e-05,) + (0.03046174197867086,) * 2 + (2.4674011002723395,),
  measurement_std=(
    1.454852672232533e-05, 1.4165133758830615e-05, 8.349287610639305e-06,
    0.0002322349404332335, 0.00023565506584964722, 0.0003376839334269693,
  ),
)
LOG_TRANSFORMER_S_FIT = FilterFit(
  process_psd=(0.010000000000000002,) * 2 + (3.1622776601683795e-05,) + (0.03046174197867086,) * 2 + (7.8026073780660985,),
  measurement_std=(
    1.645420435767264e-05, 1.650047449337292e-05, 8.509218957862017e-06,
    0.00023501405992210653, 0.00023888870537396237, 0.00039903502788976434,
  ),
)


class Estimator(NamedTuple):
  """An estimator of the thesis: pose estimator plus motion filter (docs/estimators.md)."""

  pose_estimator: str  # "gauss_newton", "neural" or "oracle"
  motion_filter: str  # "low_pass" (single frame: the raw estimate) or "kalman" (KF- estimators: smoothed pose)
  fit: FilterFit  # chapter-8 Kalman fit of the pose estimator (used by the kalman motion filter)
  checkpoint_path: str | None = None  # neural only, relative to the repository root


# The only valid `ClosedLoopConfig.estimator` values.
ESTIMATORS: dict[str, Estimator] = {
  "gauss_newton_offsets": Estimator("gauss_newton", "low_pass", GAUSS_NEWTON_OFFSETS_FIT),
  "log_mlp": Estimator("neural", "low_pass", LOG_MLP_FIT, "checkpoints/logmlp_seed42.pt"),
  "log_gnn": Estimator("neural", "low_pass", LOG_GNN_FIT, "checkpoints/loggnn_seed42.pt"),  # TensorRT only
  "log_transformer_s": Estimator("neural", "low_pass", LOG_TRANSFORMER_S_FIT, "checkpoints/logtransformer_s_seed42.pt"),
  "kf_gauss_newton_offsets": Estimator("gauss_newton", "kalman", GAUSS_NEWTON_OFFSETS_FIT),
  "kf_log_mlp": Estimator("neural", "kalman", LOG_MLP_FIT, "checkpoints/logmlp_seed42.pt"),
  "kf_log_gnn": Estimator("neural", "kalman", LOG_GNN_FIT, "checkpoints/loggnn_seed42.pt"),
  "kf_log_transformer_s": Estimator("neural", "kalman", LOG_TRANSFORMER_S_FIT, "checkpoints/logtransformer_s_seed42.pt"),
  # Not a thesis estimator: simulator ground truth for reference runs (simulation only), Kalman with the Gauss-Newton fit.
  "oracle": Estimator("oracle", "kalman", GAUSS_NEWTON_OFFSETS_FIT),
}


@dataclass(frozen=True)
class ClosedLoopConfig:
  grid_rows: int = 1
  grid_cols: int = 1
  initial_pose_mmdeg: Pose = (120.0, 120.0, 4.0, 0.0, 0.0, 0.0)  # simulator start and estimator initial guess
  # Hardware: the host finds the start pose with the log MLP over this many frames (C++ `InitialPoseEstimator`).
  initial_pose_frames: int = 400  # 0.1 s
  reference_schedule: tuple[tuple[float, Pose], ...] = (  # (start time in s, pose), piecewise constant
    (0.0, (120.0, 120.0, 4.0, 0.0, 0.0, 0.0)),
    (0.05, (122.0, 120.0, 4.0, 0.0, 0.0, 0.0)),
  )
  # Set: each schedule entry starts a trapezoidal move to its pose at its time (C++ `ScheduledMotionProfile`).
  # The hardware parameter file always uses this profile, with `MotionProfileConfig()` when None.
  motion_profile: MotionProfileConfig | None = None
  duration_s: float = 0.1
  estimator: str = "kf_gauss_newton_offsets"  # a key of ESTIMATORS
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

  def __post_init__(self) -> None:
    if self.estimator not in ESTIMATORS:
      raise ValueError(f"Unknown estimator {self.estimator!r}; valid: {', '.join(ESTIMATORS)}")

  @property
  def parts(self) -> Estimator:
    return ESTIMATORS[self.estimator]

  def kalman(self) -> KalmanConfig:
    """Kalman config of the estimator before the bandwidth rule, with the chapter-8 fit of its pose estimator."""
    kalman = self.neural.kalman if self.parts.pose_estimator == "neural" else self.gauss_newton.kalman
    return kalman.with_fit(self.parts.fit)

  def plant(self) -> SimConfig:
    return SimConfig(
      grid=GridConfig(rows=self.grid_rows, cols=self.grid_cols),
      sensor_noise_std=self.sensor_noise_std_counts,
      scaling_const_stator=SimConfig.scaling_const_stator if self.coil_field_in_hall else 0.0,  # coil field in Hall data only
      device=self.device,
      default_hover_pose_mmdeg=self.initial_pose_mmdeg,
    )
