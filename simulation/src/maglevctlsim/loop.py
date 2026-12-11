"""Adapter between MagLevSim and libmaglevctl (`maglevctl/`, the TwinCAT controller), optionally with the trajectory
planner libmlctraj (`trajectory/`) as the host would call it. Only this module uses MagLevSim.

The controller gets what the TwinCAT module gives it: raw Hall counts, drives enabled, cool drives, the PSU time to
shutdown of the simulator. Ground truth is only logged. Without the coil field in the simulated Hall data
(`scaling_const_stator = 0`) the controller runs without compensation (config override, `sim_overrides`).
"""

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from maglevsim import MagLevSim

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT / "maglevctl" / "python"))
sys.path.insert(0, str(REPOSITORY_ROOT / "trajectory" / "python"))
import maglevctl
import mlctraj

RAD_PER_PHI_INCR = 2 * math.pi / 65535  # maglevctl: phi = angle / (2 pi) * 65535
DT_S = 0.00025


@dataclass
class LoopLog:
  """Per-cycle signals. `true_pose` is the pose at Hall sampling time, global frame like `estimated_pose`."""

  true_pose: np.ndarray  # (cycles, 6) mm, deg
  estimated_pose: np.ndarray  # (cycles, 6) info area `pos`
  reference: np.ndarray  # (cycles, 6) info area `setpos`
  command: np.ndarray  # (cycles, tiles, 24, 3) [d_incr, q_incr, angle_rad] as given to MagLevSim
  hall: np.ndarray  # (cycles, tiles * 150) Hall counts given to the controller
  cycle_ns: np.ndarray  # (cycles,) wall time of `mlc_cycle`


class CycleTimer:
  """Wraps `mlc_cycle` of a `maglevctl.Controller` and records the wall time of each call."""

  def __init__(self, controller: maglevctl.Controller) -> None:
    self._call = controller._lib.mlc_cycle
    self.ns: list[int] = []
    controller._lib.mlc_cycle = self

  def __call__(self, *args):
    start = time.perf_counter_ns()
    status = self._call(*args)
    self.ns.append(time.perf_counter_ns() - start)
    return status


def to_command(result: maglevctl.Result, tiles: int) -> np.ndarray:
  """maglevctl output area -> MagLevSim command. Bit 0 of q is the drive enable bit, not current."""
  d = result.d.astype(np.float64)
  q = (result.q & ~1).astype(np.float64)
  angle = result.phi.astype(np.float64) * RAD_PER_PHI_INCR
  return np.stack([d, q, angle], axis=-1).reshape(tiles, 24, 3)


NO_COMPENSATION = "[compensation]\nname = none\n"


def sim_overrides(sim: MagLevSim) -> str | None:
  """Config overrides that match the simulator: no compensation when its Hall data hold no coil field."""
  return NO_COMPENSATION if sim.config.scaling_const_stator == 0.0 else None


def run(sim: MagLevSim, config: Path, cycles: int, initial_pose_mmdeg, overrides: str = "",
        trajectory: mlctraj.Trajectory | None = None, stop_after_done: int | None = None) -> LoopLog:
  """At most `cycles` cycles. With `trajectory` (the controller needs [sequence] name = external): started at the
  estimate once the controller has taken over, its reference goes to `mlc_set_reference` every cycle; with
  `stop_after_done`, the run ends that many cycles after the program has ended."""
  controller = maglevctl.Controller(config, overrides=(sim_overrides(sim) or "") + overrides or None)
  if controller.tiles != sim.tile_count:
    raise ValueError(f"{config} has {controller.tiles} tiles, the simulator {sim.tile_count}")
  timer = CycleTimer(controller)
  sim.reset(np.asarray(initial_pose_mmdeg, dtype=np.float32))
  reference = sim.config.default_hover_pose_mmdeg  # MagLevSim needs one; only its own controller uses it
  psu_ms = sim.config.pc_time_to_shutdown_ms

  command = np.zeros((sim.tile_count, 24, 3))
  rows = {name: [] for name in ("true_pose", "estimated_pose", "reference", "command", "hall")}
  remaining, started = None, False
  for _ in range(cycles):
    if remaining is not None:
      if remaining == 0:
        break
      remaining -= 1
    true_pose = sim.actual_pose_global_mmdeg().detach().cpu().double().numpy()
    # Hall data of this step: sampled at `true_pose`, with the coil field of `command` (the one applied now).
    result = sim.step(reference, command_dqphi=command)
    hall = result.hall_sensor_measurements.detach().cpu().double().numpy().reshape(-1)
    output = controller.cycle(hall, psu_time_to_shutdown_ms=psu_ms)
    command = to_command(output, sim.tile_count)  # acts in the next cycle
    if trajectory is not None:
      if not started and controller.controlling():
        trajectory.start(output.pos)
        started = True
      if started:
        state, pose, velocity, acceleration = trajectory.step(DT_S)
        controller.set_reference(None if state == mlctraj.LANDED else pose, velocity, acceleration)
        if remaining is None and stop_after_done is not None and state != mlctraj.MOVING:
          remaining = stop_after_done
    for name, value in zip(rows, (true_pose, output.pos, output.setpos, command, hall), strict=True):
      rows[name].append(value)
  controller.close()
  return LoopLog(**{name: np.stack(values) for name, values in rows.items()}, cycle_ns=np.asarray(timer.ns))


def replay(config: Path, hall: np.ndarray, psu_time_to_shutdown_ms: float,
           overrides: str | None = None) -> tuple[np.ndarray, np.ndarray]:
  """Runs a fresh controller on recorded Hall frames in a tight loop. Returns (estimated poses, cycle times in ns).

  The controller is deterministic, so the poses equal those of the closed loop; the times are free of the simulator's
  cache and scheduler effects.
  """
  controller = maglevctl.Controller(config, overrides=overrides)
  timer = CycleTimer(controller)
  poses = np.stack([controller.cycle(frame, psu_time_to_shutdown_ms=psu_time_to_shutdown_ms).pos for frame in hall])
  controller.close()
  return poses, np.asarray(timer.ns)


def network_ns(config: Path, hall: np.ndarray) -> np.ndarray:
  """Wall time of `mlc_network_infer` per call on the first tile of each Hall frame (raw, uncompensated counts)."""
  controller = maglevctl.Controller(config)
  infer = controller._lib.mlc_network_infer
  inputs = [np.ascontiguousarray(frame[:150], dtype=np.float32) for frame in hall]
  out = np.zeros(8, dtype=np.float32)
  pointer = maglevctl.C.POINTER(maglevctl.C.c_float)
  out_pointer = out.ctypes.data_as(pointer)
  in_pointers = [x.ctypes.data_as(pointer) for x in inputs]
  times = []
  for x in in_pointers:
    start = time.perf_counter_ns()
    if infer(controller._h, x, out_pointer) < 0:
      raise RuntimeError(controller._lib.mlc_last_error(controller._h).decode())
    times.append(time.perf_counter_ns() - start)
  controller.close()
  return np.asarray(times)


def pose_error(log: LoopLog) -> np.ndarray:
  """Estimate minus truth, (cycles, 6); yaw wrapped to [-45, 45) deg (the mover looks the same after 90 deg)."""
  error = log.estimated_pose - log.true_pose
  error[:, 5] = (error[:, 5] + 45.0) % 90.0 - 45.0
  return error
