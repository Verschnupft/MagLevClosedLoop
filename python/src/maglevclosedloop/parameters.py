"""Parameter files for a host without Python: the C++ `ParameterFile` and `ConfiguredLoop`
(`cpp/include/maglevcontrol/parameters.hpp`, `configured_loop.hpp`).

`parameter_text` writes the values that `factory.py` gives the C++ stages: the plant model, the final controller gains
and Kalman Q or low-pass cutoff (after IMC and the bandwidth rule), the actuation, the plausibility checks and the start
pose and the motion sequence (`reference_schedule` as targets of the trapezoidal profile). `network_bytes` writes the CPU MLP of a checkpoint. Both describe the CPU stages only (no CUDA or TensorRT).
"""

import struct
from pathlib import Path

import numpy as np

from .config import ESTIMATORS, ClosedLoopConfig, MotionProfileConfig
from .native import (
  _ACTIVATIONS,
  _DECODERS,
  REPOSITORY_ROOT,
  _floats,
  cpu_network,
  imc_cascade_gains,
  kalman_config_for_controller,
  low_pass_cutoff_for_controller,
)
from .plant import plant_arrays

NETWORK_MAGIC = b"MLCNET01"


def _value(value) -> str:
  if isinstance(value, bool | np.bool_):
    return str(int(value))
  if isinstance(value, int | np.integer):
    return str(int(value))
  return " ".join(repr(float(item)) for item in np.ravel(np.asarray(value, dtype=np.float64)))


def parameter_text(config: ClosedLoopConfig) -> str:
  parts = config.parts
  if parts.pose_estimator not in ("gauss_newton", "neural"):
    raise ValueError(f"The oracle needs the simulator; a parameter file cannot describe {config.estimator!r}")
  plant = config.plant()
  arrays = plant_arrays(plant)
  controller = imc_cascade_gains(config.controller_tuning, plant)
  if parts.motion_filter == "kalman":
    kalman = kalman_config_for_controller(config.kalman(), controller, plant)
    motion_filter = {f"kalman.{name}": getattr(kalman, name) for name in (
      "process_psd", "measurement_std", "initial_rate_std", "initial_acceleration_std", "control_input",
    )}
  else:
    motion_filter = {"low_pass.cutoff_rad_s": low_pass_cutoff_for_controller(config.low_pass, controller, plant)}
  checks = config.plausibility
  motion = config.motion_profile or MotionProfileConfig()  # the hardware never gets setpoint steps
  margin = checks.xy_margin_mm
  width_mm, height_mm = (count * arrays.tile_size_m * 1000.0 for count in (arrays.grid_cols, arrays.grid_rows))
  values = {
    "estimator": parts.pose_estimator,
    "motion_filter": parts.motion_filter,
    "initial_pose.frames": config.initial_pose_frames,
    **{f"plant.{name}": getattr(arrays, name) for name in (
      "grid_rows", "grid_cols", "tile_size_m", "sensor_positions_m", "sensor_element_offsets_m", "coil_centers_m",
      "coil_is_x", "magnet_offsets_m", "magnet_dimensions_m", "magnet_polarizations_t", "counts_per_tesla",
      "coil_limit_incr", "mover_mass_kg", "inertia_kg_m2", "linear_damping_N_s_per_m", "angular_damping_N_m_s_per_rad",
      "gravity_m_s2", "com_offset_local_m", "dt_s",
    )},
    "gauss_newton.max_iterations": config.gauss_newton.max_iterations,
    "gauss_newton.step_tolerance": config.gauss_newton.step_tolerance,
    **motion_filter,
    **{f"controller.{name}": getattr(controller, name) for name in (
      "position_kp_per_s", "velocity_kp", "velocity_ki", "wrench_offset",
    )},
    **{f"actuation.{name}": value for name, value in vars(config.actuation).items()},
    "plausibility.max_hall_counts": checks.max_hall_counts,
    "plausibility.x_range_mm": (-margin, width_mm + margin),
    "plausibility.y_range_mm": (-margin, height_mm + margin),
    "plausibility.z_range_mm": checks.z_range_mm,
    "plausibility.max_tilt_deg": checks.max_tilt_deg,
    "plausibility.max_innovation": checks.max_innovation,
    "plausibility.max_rejected_cycles": checks.max_rejected_cycles,
    **{f"motion.{name}": value for name, value in vars(motion).items()},
    "motion.target_times_s": [time_s for time_s, _ in config.reference_schedule],
    # Relative to the start pose: the host gives the real one, `initial_pose_mmdeg` only defines the offsets.
    "motion.target_offsets_mmdeg": [np.subtract(pose, config.initial_pose_mmdeg) for _, pose in config.reference_schedule],
  }
  lines = [
    "# MagLevClosedLoop parameters (written by maglevclosedloop.parameters). Units in the key names; pose mm and deg.",
    "# estimator: gauss_newton, or neural (needs the network file). motion_filter: kalman, or low_pass.",
  ]
  lines += [f"{key} = {value if isinstance(value, str) else _value(value)}" for key, value in values.items()]
  return "\n".join(lines) + "\n"


def network_bytes(checkpoint_path: str | Path) -> bytes:
  """The network file of the CPU MLP (format in `parameters.hpp`, `read_network`)."""
  network = cpu_network(checkpoint_path)
  data = bytearray(NETWORK_MAGIC)
  data += struct.pack("<I", len(network.layers))
  for weight, bias, activation in network.layers:
    weight, bias = _floats(weight), _floats(bias)
    data += struct.pack("<III", weight.shape[1], weight.shape[0], _ACTIVATIONS[activation])
    data += weight.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
  stats = {key: _floats(network.normalization[key]).reshape(-1).astype("<f4") for key in (
    "input_mean", "input_std", "output_mean", "output_std")}
  data += stats["input_mean"].tobytes() + stats["input_std"].tobytes()
  data += struct.pack("<I", stats["output_mean"].size) + stats["output_mean"].tobytes() + stats["output_std"].tobytes()
  data += struct.pack("<II", _DECODERS[network.decoder], int(network.uz_from_tilt))
  return bytes(data)


def write_parameter_files(config: ClosedLoopConfig, directory: str | Path) -> None:
  """`parameters.txt` and `network.bin` (`network_checkpoint`) in `directory`."""
  directory = Path(directory)
  directory.mkdir(parents=True, exist_ok=True)
  (directory / "parameters.txt").write_text(parameter_text(config), encoding="ascii", newline="\n")
  (directory / "network.bin").write_bytes(network_bytes(REPOSITORY_ROOT / network_checkpoint(config)))


def network_checkpoint(config: ClosedLoopConfig) -> str:
  """The network file: the CPU MLP of a neural estimator, else the log MLP (`ConfiguredInitialPose` needs one)."""
  return config.parts.checkpoint_path or ESTIMATORS["log_mlp"].checkpoint_path
