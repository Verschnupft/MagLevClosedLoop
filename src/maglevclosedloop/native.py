"""Python adapter of the C++ control library in `cpp/` (C interface `cpp/include/maglevcontrol/c_api.h`).

The stage logic lives only in C++. These classes hold one C++ stage each and convert between torch
tensors and the C arrays. On first use the library is built with the CMake and Ninja of this environment.
"""

import ctypes
import dataclasses
import shutil
import subprocess
import sys
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from maglevsim.config import SimConfig

from .config import (
  CascadedPidConfig,
  GaussNewtonConfig,
  HalbachActuationConfig,
  ImcTuningConfig,
  KalmanConfig,
  LowPassConfig,
)
from .plant import plant_arrays

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CPP_DIR = REPOSITORY_ROOT / "cpp"
BUILD_DIR = CPP_DIR / "build"
LIBRARY_PATH = BUILD_DIR / ("maglevcontrol.dll" if sys.platform == "win32" else "maglevcontrol.so")

_double_p = ctypes.POINTER(ctypes.c_double)
_float_p = ctypes.POINTER(ctypes.c_float)
_Axes = ctypes.c_double * 6


class _PlantConfig(ctypes.Structure):
  _fields_ = [
    ("grid_rows", ctypes.c_int), ("grid_cols", ctypes.c_int), ("tile_size_m", ctypes.c_double),
    ("sensor_positions_m", _double_p), ("sensor_element_offsets_m", ctypes.c_double * 9),
    ("coil_centers_m", _double_p), ("coil_is_x", ctypes.POINTER(ctypes.c_ubyte)),
    ("magnet_count", ctypes.c_int), ("magnet_offsets_m", _double_p), ("magnet_dimensions_m", _double_p),
    ("magnet_polarizations_t", _double_p), ("counts_per_tesla", ctypes.c_double), ("coil_limit_incr", ctypes.c_double),
    ("mover_mass_kg", ctypes.c_double), ("inertia_kg_m2", ctypes.c_double * 3),
    ("linear_damping_N_s_per_m", ctypes.c_double * 3), ("angular_damping_N_m_s_per_rad", ctypes.c_double * 3),
    ("gravity_m_s2", ctypes.c_double * 3), ("dt_s", ctypes.c_double),
  ]


class _KalmanConfig(ctypes.Structure):
  _fields_ = [
    ("motion_model", ctypes.c_int), ("process_psd", _Axes), ("measurement_std", _Axes),
    ("initial_rate_std", _Axes), ("initial_acceleration_std", _Axes),
  ]


class _CascadedPidConfig(ctypes.Structure):
  _fields_ = [
    ("position_kp_per_s", _Axes), ("velocity_kp", _Axes), ("velocity_ki", _Axes), ("velocity_kd", _Axes),
    ("derivative_filter_n", ctypes.c_double), ("wrench_offset", _Axes),
  ]


class _ImcTuningConfig(ctypes.Structure):
  _fields_ = [("lambda_velocity_s", _Axes), ("position_to_velocity_ratio", ctypes.c_double)]


class _HalbachActuationConfig(ctypes.Structure):
  _fields_ = [
    ("halbach_offset_large_mm", ctypes.c_double), ("halbach_offset_small_mm", ctypes.c_double),
    ("halbach_dims_mm", ctypes.c_double * 2), ("coil_dims_mm", ctypes.c_double * 2),
    ("pole_pair_length_mm", ctypes.c_double), ("coil_ref_offset_mm", ctypes.c_double),
    ("phi_offset_rad", ctypes.c_double * 2), ("force_k_xy_N_per_incr", ctypes.c_double),
    ("force_k_z_poly", ctypes.c_double * 3),
  ]


class _DenseLayer(ctypes.Structure):
  _fields_ = [
    ("in_dim", ctypes.c_int), ("out_dim", ctypes.c_int), ("weights", _float_p), ("bias", _float_p),
    ("activation", ctypes.c_int),
  ]


_MOTION_MODELS = {"cv": 0, "ca": 1}
_ACTIVATIONS = {"identity": 0, "relu": 1, "gelu": 2, "silu": 3, "elu": 4, "tanh": 5, "leaky_relu": 6}
_DECODERS = {"direct": 0, "unit_vector": 1}
_P = ctypes.c_void_p
_SIGNATURES = {
  "mlc_last_error": (ctypes.c_char_p, []),
  "mlc_plant_create": (_P, [ctypes.POINTER(_PlantConfig)]),
  "mlc_piecewise_constant_reference_create": (_P, [ctypes.c_int, _double_p, _double_p]),
  "mlc_reference_pose": (ctypes.c_int, [_P, ctypes.c_double, _double_p]),
  "mlc_no_coil_field_compensation_create": (_P, []),
  "mlc_compensation_compensate": (ctypes.c_int, [_P, ctypes.c_int, _double_p, _double_p, _double_p]),
  "mlc_gauss_newton_estimator_create": (_P, [_P, ctypes.c_int, ctypes.c_double]),
  "mlc_neural_estimator_create": (
    _P, [_P, ctypes.c_int, ctypes.POINTER(_DenseLayer), _float_p, _float_p, _float_p, _float_p, ctypes.c_int, ctypes.c_int],
  ),
  "mlc_oracle_estimator_create": (_P, []),
  "mlc_oracle_estimator_set_pose": (ctypes.c_int, [_P, _double_p]),
  "mlc_estimator_estimate": (ctypes.c_int, [_P, ctypes.c_int, _double_p, _double_p, _double_p, _double_p]),
  "mlc_kalman_filter_create": (_P, [ctypes.POINTER(_KalmanConfig), ctypes.c_double]),
  "mlc_low_pass_difference_filter_create": (_P, [ctypes.c_double, ctypes.c_double]),
  "mlc_finite_difference_filter_create": (_P, [ctypes.c_double]),
  "mlc_motion_filter_reset": (ctypes.c_int, [_P, _double_p]),
  "mlc_motion_filter_predict": (ctypes.c_int, [_P, _double_p]),
  "mlc_motion_filter_update": (ctypes.c_int, [_P, _double_p, _double_p, _double_p]),
  "mlc_cascaded_pid_controller_create": (_P, [ctypes.POINTER(_CascadedPidConfig), ctypes.c_double]),
  "mlc_controller_reset": (ctypes.c_int, [_P]),
  "mlc_controller_compute": (ctypes.c_int, [_P, _double_p, _double_p, _double_p, _double_p, _double_p]),
  "mlc_halbach_dq_actuation_create": (_P, [_P, ctypes.POINTER(_HalbachActuationConfig)]),
  "mlc_actuation_compute": (ctypes.c_int, [_P, ctypes.c_int, _double_p, _double_p, _double_p, _double_p]),
  "mlc_imc_cascade_gains": (ctypes.c_int, [ctypes.POINTER(_ImcTuningConfig), _P, ctypes.POINTER(_CascadedPidConfig)]),
  "mlc_process_psd_for_bandwidth": (ctypes.c_int, [_double_p, ctypes.POINTER(_KalmanConfig), ctypes.c_double, _double_p]),
  "mlc_kalman_config_for_controller": (
    ctypes.c_int, [ctypes.POINTER(_KalmanConfig), ctypes.c_double, ctypes.POINTER(_CascadedPidConfig), _P, ctypes.POINTER(_KalmanConfig)],
  ),
  "mlc_control_loop_create": (_P, []),
  "mlc_control_loop_init": (ctypes.c_int, [_P, _P, _P, _P, _P, _P, ctypes.c_int, _double_p]),
  "mlc_control_loop_reset": (ctypes.c_int, [_P, _double_p]),
  "mlc_control_loop_step": (ctypes.c_int, [_P, ctypes.c_int, _double_p, _double_p, _double_p, _double_p, _double_p]),
}
_DESTROY = ("plant", "reference", "compensation", "estimator", "motion_filter", "controller", "actuation", "control_loop")


def build_library() -> None:
  """Configure (once) and build `cpp/` with CMake and Ninja; Ninja rebuilds only changed sources."""
  scripts = str(Path(sys.executable).parent)
  cmake = shutil.which("cmake", path=scripts) or shutil.which("cmake")
  ninja = shutil.which("ninja", path=scripts) or shutil.which("ninja")
  if cmake is None or ninja is None:
    raise RuntimeError("CMake and Ninja are needed to build cpp/ (dev dependencies: run `uv sync`)")
  commands = [[cmake, "--build", str(BUILD_DIR)]]
  if not (BUILD_DIR / "CMakeCache.txt").exists():
    commands.insert(0, [cmake, "-S", str(CPP_DIR), "-B", str(BUILD_DIR), "-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}"])
  for command in commands:
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
      raise RuntimeError(f"Building the C++ library failed:\n{result.stdout}\n{result.stderr}")


@cache
def library() -> ctypes.CDLL:
  build_library()
  lib = ctypes.CDLL(str(LIBRARY_PATH))
  for name, (restype, argtypes) in _SIGNATURES.items():
    function = getattr(lib, name)
    function.restype, function.argtypes = restype, argtypes
  for kind in _DESTROY:
    getattr(lib, f"mlc_{kind}_destroy").argtypes = [_P]
  return lib


def _error() -> RuntimeError:
  return RuntimeError(library().mlc_last_error().decode())


def _check(status: int) -> None:
  if status != 0:
    raise _error()


def _doubles(values, size: int | None = None) -> np.ndarray:
  array = np.ascontiguousarray(torch.as_tensor(values, dtype=torch.float64).detach().cpu().numpy(), dtype=np.float64)
  if size is not None and array.size != size:
    raise ValueError(f"expected {size} values, got {array.size}")
  return array


def _floats(values) -> np.ndarray:
  return np.ascontiguousarray(torch.as_tensor(values).detach().cpu().numpy(), dtype=np.float32)


def _ptr(array: np.ndarray | torch.Tensor):
  if isinstance(array, torch.Tensor):
    return ctypes.cast(array.data_ptr(), _double_p)
  return array.ctypes.data_as(_float_p if array.dtype == np.float32 else _double_p)


def _axes(values) -> ctypes.Array:
  return _Axes(*_doubles(values, 6).tolist())


def _out(*shape: int) -> torch.Tensor:
  return torch.empty(shape, dtype=torch.float64)


class _Handle:
  """Owns one C object; `_kind` names its destroy function."""

  _kind = ""

  def __init__(self, handle: int | None) -> None:
    if not handle:
      raise _error()
    self._handle = handle

  def __del__(self) -> None:
    if getattr(self, "_handle", None):
      getattr(library(), f"mlc_{self._kind}_destroy")(self._handle)
      self._handle = None


class PlantModel(_Handle):
  """Nominal plant (geometry, magnets, rigid body) from MagLevSim, as the C++ `PlantModel`."""

  _kind = "plant"

  def __init__(self, plant: SimConfig) -> None:
    arrays = plant_arrays(plant)
    self.tile_count = arrays.grid_rows * arrays.grid_cols
    keep = {name: np.ascontiguousarray(getattr(arrays, name), dtype=np.float64) for name in (
      "sensor_positions_m", "coil_centers_m", "magnet_offsets_m", "magnet_dimensions_m", "magnet_polarizations_t")}
    coil_is_x = np.ascontiguousarray(arrays.coil_is_x, dtype=np.uint8)
    config = _PlantConfig(
      grid_rows=arrays.grid_rows, grid_cols=arrays.grid_cols, tile_size_m=arrays.tile_size_m,
      sensor_element_offsets_m=(ctypes.c_double * 9)(*arrays.sensor_element_offsets_m.reshape(-1).tolist()),
      coil_is_x=coil_is_x.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), magnet_count=len(keep["magnet_offsets_m"]),
      counts_per_tesla=arrays.counts_per_tesla, coil_limit_incr=arrays.coil_limit_incr, mover_mass_kg=arrays.mover_mass_kg,
      inertia_kg_m2=(ctypes.c_double * 3)(*arrays.inertia_kg_m2),
      linear_damping_N_s_per_m=(ctypes.c_double * 3)(*arrays.linear_damping_N_s_per_m),
      angular_damping_N_m_s_per_rad=(ctypes.c_double * 3)(*arrays.angular_damping_N_m_s_per_rad),
      gravity_m_s2=(ctypes.c_double * 3)(*arrays.gravity_m_s2), dt_s=arrays.dt_s,
      **{name: _ptr(array) for name, array in keep.items()},
    )
    super().__init__(library().mlc_plant_create(ctypes.byref(config)))  # the C++ side copies the arrays


class PiecewiseConstantReference(_Handle):
  """Setpoint steps: each `(start_time_s, pose)` holds until the next one starts."""

  _kind = "reference"

  def __init__(self, schedule) -> None:
    times = _doubles([time_s for time_s, _ in schedule])
    poses = _doubles([pose for _, pose in schedule], 6 * len(schedule))
    super().__init__(library().mlc_piecewise_constant_reference_create(len(schedule), _ptr(times), _ptr(poses)))

  def pose_mmdeg(self, time_s: float) -> torch.Tensor:
    pose = _out(6)
    _check(library().mlc_reference_pose(self._handle, time_s, _ptr(pose)))
    return pose


class NoCoilFieldCompensation(_Handle):
  """Pass Hall data through unchanged (no stator field removed)."""

  _kind = "compensation"

  def __init__(self) -> None:
    super().__init__(library().mlc_no_coil_field_compensation_create())

  def compensate(self, hall_counts, coil_currents_abc) -> torch.Tensor:
    tile_count = torch.as_tensor(hall_counts).numel() // 150
    hall, currents = _doubles(hall_counts, tile_count * 150), _doubles(coil_currents_abc, tile_count * 72)
    out = _out(tile_count, 50, 3)
    _check(library().mlc_compensation_compensate(self._handle, tile_count, _ptr(hall), _ptr(currents), _ptr(out)))
    return out


class _Estimator(_Handle):
  _kind = "estimator"

  def estimate(self, hall_counts, prior_mmdeg, initial_mmdeg) -> torch.Tensor:
    """Pose `(6,)` from Hall data `(tile_count, 50, 3)` in counts, order `[By, Bx, Bz]`."""
    hall = _doubles(hall_counts)
    prior, initial, pose = _doubles(prior_mmdeg, 6), _doubles(initial_mmdeg, 6), _out(6)
    _check(library().mlc_estimator_estimate(self._handle, hall.size // 150, _ptr(hall), _ptr(prior), _ptr(initial), _ptr(pose)))
    return pose


class GaussNewtonPoseEstimator(_Estimator):
  def __init__(self, plant: SimConfig, config: GaussNewtonConfig) -> None:
    model = PlantModel(plant)
    super().__init__(library().mlc_gauss_newton_estimator_create(model._handle, config.max_iterations, config.step_tolerance))


class OracleEstimator(_Estimator):
  """Returns the pose given by `set_true_pose` (simulator ground truth). For testing the other stages only."""

  def __init__(self) -> None:
    super().__init__(library().mlc_oracle_estimator_create())

  def set_true_pose(self, pose_mmdeg) -> None:
    _check(library().mlc_oracle_estimator_set_pose(self._handle, _ptr(_doubles(pose_mmdeg, 6))))


class NeuralPoseEstimator(_Estimator):
  """MLP on the 50-sensor window under the mover. `layers`: `(weight (out, in), bias (out,), activation)` per layer."""

  def __init__(self, plant: SimConfig, layers, normalization: dict, decoder: str, uz_from_tilt: bool = False) -> None:
    arrays = [(_floats(weight), _floats(bias), activation) for weight, bias, activation in layers]
    dense = (_DenseLayer * len(arrays))(*[
      _DenseLayer(weight.shape[1], weight.shape[0], _ptr(weight), _ptr(bias), _ACTIVATIONS[activation])
      for weight, bias, activation in arrays
    ])
    stats = [_floats(normalization[key]) for key in ("input_mean", "input_std", "output_mean", "output_std")]
    model = PlantModel(plant)
    super().__init__(library().mlc_neural_estimator_create(
      model._handle, len(arrays), dense, *(_ptr(s) for s in stats), _DECODERS[decoder], int(uz_from_tilt),
    ))

  @classmethod
  def from_checkpoint(cls, plant: SimConfig, path: str | Path) -> "NeuralPoseEstimator":
    """Read a slim checkpoint (inference part only, see `docs/architecture.md`). Only the plain MLP with a dual linear head is ported."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model, weights = checkpoint["model"], checkpoint["state_dict"]
    supported = (
      model["kind"] == "mlp" and model["head_kind"] == "linear" and model["dual_head"] and model["covariance_head"] == "none"
      and not (model["use_batch_norm"] or model["use_layer_norm"] or model["use_residual_connections"])
    )
    if not supported:
      raise NotImplementedError(f"Network not ported: {model['kind']}")
    hidden = [
      (weights[f"encoder.hidden_blocks.{i}.linear.weight"], weights[f"encoder.hidden_blocks.{i}.linear.bias"], model["activation"])
      for i in range(len(model["hidden_dims"]))
    ]
    # The translation and orientation heads read the same features, so they stack into one output layer.
    head = (
      torch.cat([weights["head.translation.weight"], weights["head.orientation.weight"]]),
      torch.cat([weights["head.translation.bias"], weights["head.orientation.bias"]]),
      "identity",
    )
    decoders = {8: "unit_vector", 6: "direct"}
    if model["output_dim"] not in decoders:
      raise NotImplementedError(f"No decoding for output_dim {model['output_dim']}")
    return cls(plant, [*hidden, head], checkpoint["normalization"], decoders[model["output_dim"]], checkpoint["data"]["uz_from_tilt"])


class _MotionFilter(_Handle):
  _kind = "motion_filter"

  def reset(self, initial_pose_mmdeg) -> None:
    _check(library().mlc_motion_filter_reset(self._handle, _ptr(_doubles(initial_pose_mmdeg, 6))))

  def predict(self) -> torch.Tensor:
    pose = _out(6)
    _check(library().mlc_motion_filter_predict(self._handle, _ptr(pose)))
    return pose

  def update(self, pose_mmdeg) -> tuple[torch.Tensor, torch.Tensor]:
    """Pose `(6,)` and velocity `(6,)` in mm/s and deg/s from the estimated pose."""
    pose, velocity = _out(6), _out(6)
    _check(library().mlc_motion_filter_update(self._handle, _ptr(_doubles(pose_mmdeg, 6)), _ptr(pose), _ptr(velocity)))
    return pose, velocity


def _kalman_struct(config: KalmanConfig) -> _KalmanConfig:
  return _KalmanConfig(
    _MOTION_MODELS[config.motion_model], _axes(config.process_psd), _axes(config.measurement_std),
    _axes(config.initial_rate_std), _axes(config.initial_acceleration_std),
  )


class LinearKalmanFilter(_MotionFilter):
  """Uses `config.process_psd` as given; `kalman_config_for_controller` applies the bandwidth rule."""

  def __init__(self, config: KalmanConfig, dt_s: float) -> None:
    super().__init__(library().mlc_kalman_filter_create(ctypes.byref(_kalman_struct(config)), dt_s))


class LowPassDifferenceFilter(_MotionFilter):
  def __init__(self, config: LowPassConfig, dt_s: float) -> None:
    super().__init__(library().mlc_low_pass_difference_filter_create(config.cutoff_hz, dt_s))


class FiniteDifferenceFilter(_MotionFilter):
  def __init__(self, dt_s: float) -> None:
    super().__init__(library().mlc_finite_difference_filter_create(dt_s))


def _pid_struct(config: CascadedPidConfig) -> _CascadedPidConfig:
  return _CascadedPidConfig(
    _axes(config.position_kp_per_s), _axes(config.velocity_kp), _axes(config.velocity_ki), _axes(config.velocity_kd),
    config.derivative_filter_n, _axes(config.wrench_offset),
  )


class CascadedPidController(_Handle):
  _kind = "controller"

  def __init__(self, config: CascadedPidConfig, dt_s: float) -> None:
    super().__init__(library().mlc_cascaded_pid_controller_create(ctypes.byref(_pid_struct(config)), dt_s))

  def reset(self) -> None:
    _check(library().mlc_controller_reset(self._handle))

  def compute(self, pose_mmdeg, velocity, reference_mmdeg, achieved_wrench=None) -> torch.Tensor:
    """Wrench `(6,)`; `achieved_wrench` (None in the first cycle) feeds the anti-windup."""
    achieved = None if achieved_wrench is None else _doubles(achieved_wrench, 6)
    wrench = _out(6)
    _check(library().mlc_controller_compute(
      self._handle, _ptr(_doubles(pose_mmdeg, 6)), _ptr(_doubles(velocity, 6)), _ptr(_doubles(reference_mmdeg, 6)),
      None if achieved is None else _ptr(achieved), _ptr(wrench),
    ))
    return wrench


class HalbachDqActuation(_Handle):
  _kind = "actuation"

  def __init__(self, plant: SimConfig, config: HalbachActuationConfig) -> None:
    c = config
    struct = _HalbachActuationConfig(
      c.halbach_offset_large_mm, c.halbach_offset_small_mm, (ctypes.c_double * 2)(*c.halbach_dims_mm),
      (ctypes.c_double * 2)(*c.coil_dims_mm), c.pole_pair_length_mm, c.coil_ref_offset_mm,
      (ctypes.c_double * 2)(*c.phi_offset_rad), c.force_k_xy_N_per_incr, (ctypes.c_double * 3)(*c.force_k_z_poly),
    )
    self.tile_count = plant.grid.tile_count
    model = PlantModel(plant)
    super().__init__(library().mlc_halbach_dq_actuation_create(model._handle, ctypes.byref(struct)))

  def compute(self, wrench, pose_mmdeg) -> tuple[torch.Tensor, torch.Tensor]:
    """Coil command `(tile_count, 24, 3)` as `[d_incr, q_incr, electrical_angle_rad]`, and the wrench it achieves."""
    command, achieved = _out(self.tile_count, 24, 3), _out(6)
    _check(library().mlc_actuation_compute(
      self._handle, self.tile_count, _ptr(_doubles(wrench, 6)), _ptr(_doubles(pose_mmdeg, 6)), _ptr(command), _ptr(achieved),
    ))
    return command, achieved


def imc_cascade_gains(tuning: ImcTuningConfig, plant: SimConfig) -> CascadedPidConfig:
  struct = _ImcTuningConfig(_axes(tuning.lambda_velocity_s), tuning.position_to_velocity_ratio)
  gains, model = _CascadedPidConfig(), PlantModel(plant)
  _check(library().mlc_imc_cascade_gains(ctypes.byref(struct), model._handle, ctypes.byref(gains)))
  return CascadedPidConfig(
    position_kp_per_s=tuple(gains.position_kp_per_s), velocity_kp=tuple(gains.velocity_kp),
    velocity_ki=tuple(gains.velocity_ki), velocity_kd=tuple(gains.velocity_kd), wrench_offset=tuple(gains.wrench_offset),
  )


def process_psd_for_bandwidth(bandwidth_rad_s, config: KalmanConfig, dt_s: float) -> tuple[float, ...]:
  psd = _Axes()
  _check(library().mlc_process_psd_for_bandwidth(_ptr(_doubles(bandwidth_rad_s, 6)), ctypes.byref(_kalman_struct(config)), dt_s, psd))
  return tuple(psd)


def kalman_config_for_controller(config: KalmanConfig, controller: CascadedPidConfig, plant: SimConfig) -> KalmanConfig:
  """`config` with Q from the controller bandwidth, or unchanged when `bandwidth_factor` is None."""
  if config.bandwidth_factor is None:
    return config
  out, model = _KalmanConfig(), PlantModel(plant)
  _check(library().mlc_kalman_config_for_controller(
    ctypes.byref(_kalman_struct(config)), config.bandwidth_factor, ctypes.byref(_pid_struct(controller)),
    model._handle, ctypes.byref(out),
  ))
  return dataclasses.replace(config, process_psd=tuple(out.process_psd))


class CycleResult(NamedTuple):
  estimated_pose: torch.Tensor
  filtered_pose: torch.Tensor
  velocity: torch.Tensor
  wrench: torch.Tensor
  achieved_wrench: torch.Tensor


class ControlLoop(_Handle):
  """The C++ `ControlLoop`: one cycle from Hall data to coil command. Two-phase set-up as on the hardware host:
  construct, then `init` with the stages. The loop does not own the stages, so this object keeps them alive.
  """

  _kind = "control_loop"

  def __init__(self) -> None:
    super().__init__(library().mlc_control_loop_create())
    self._stages = ()

  def init(self, compensation, estimator, motion_filter, controller, actuation: HalbachDqActuation, initial_pose_mmdeg) -> None:
    self.tile_count = actuation.tile_count
    stages = (compensation, estimator, motion_filter, controller, actuation)
    _check(library().mlc_control_loop_init(
      self._handle, *(stage._handle for stage in stages), self.tile_count, _ptr(_doubles(initial_pose_mmdeg, 6)),
    ))
    self._stages = stages

  def reset(self, initial_pose_mmdeg) -> None:
    _check(library().mlc_control_loop_reset(self._handle, _ptr(_doubles(initial_pose_mmdeg, 6))))

  def step(self, hall_counts, coil_currents_abc, reference_mmdeg) -> tuple[torch.Tensor, CycleResult]:
    hall = _doubles(hall_counts, self.tile_count * 150)
    currents = _doubles(coil_currents_abc, self.tile_count * 72)
    command, cycle = _out(self.tile_count, 24, 3), _out(5, 6)
    _check(library().mlc_control_loop_step(
      self._handle, self.tile_count, _ptr(hall), _ptr(currents), _ptr(_doubles(reference_mmdeg, 6)), _ptr(command), _ptr(cycle),
    ))
    return command, CycleResult(*cycle)
