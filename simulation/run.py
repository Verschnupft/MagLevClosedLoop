"""Closed loop: MagLevSim + libmaglevctl. Edit the values below, then in `simulation/` (WSL): `python run.py`.

Prints the per-axis estimation error against ground truth and the cycle times of `mlc_cycle`, and saves the log to
`outputs/simulation/`.
"""

import time

import numpy as np
import torch
from maglevsim import MagLevSim, ZeroController
from maglevsim.config import GridConfig, SimConfig

from maglevctlsim.loop import REPOSITORY_ROOT, network_ns, pose_error, replay, run

CONFIG = REPOSITORY_ROOT / "maglevctl" / "configs" / "apm4330.ini"  # its [tiles] must match the grid
GRID_ROWS, GRID_COLS = 1, 1
INITIAL_POSE_MMDEG = (124.0, 117.0, 0.0, 0.0, 0.0, 4.0)  # lying, a few mm / deg off the tile centre
CYCLES = 12000  # rest 500 + settle 4000 cycles, then lift-off to 4 mm at 1 um per cycle (maglevctl.cpp)
SENSOR_NOISE_STD_COUNTS = 4.0
CURRENT_DYNAMICS = False  # MagLevSim: drive delay and current / eddy-current lag
NETWORK_CONFIGS = tuple(sorted((REPOSITORY_ROOT / "simulation" / "configs").glob("*.ini")))  # `mlc_network_infer` timed
SIM_DEVICE = None  # None: CUDA when available
SEED = 0
AXES = ("x_mm", "y_mm", "z_mm", "roll_deg", "pitch_deg", "yaw_deg")


def percentiles_us(ns: np.ndarray) -> str:
  us = ns / 1000.0
  return f"median {np.median(us):7.1f}  p99 {np.percentile(us, 99):7.1f}  max {us.max():7.1f} us"


def main() -> None:
  torch.manual_seed(SEED)
  plant = SimConfig(
    grid=GridConfig(rows=GRID_ROWS, cols=GRID_COLS),
    sensor_noise_std=SENSOR_NOISE_STD_COUNTS,
    enable_current_dynamics=CURRENT_DYNAMICS,
    device=SIM_DEVICE,
  )
  sim = MagLevSim(config=plant, controller=ZeroController())
  start = time.perf_counter()
  log = run(sim, CONFIG, CYCLES, INITIAL_POSE_MMDEG)
  print(f"{CYCLES} cycles in {time.perf_counter() - start:.0f} s ({sim.device})")

  error = pose_error(log)
  settled = slice(100, None)  # the first cycles hold the start guess until the fit tracks
  print("estimate - truth, cycles 100..end:")
  for axis, name in enumerate(AXES):
    e = error[settled, axis]
    print(f"  {name:9s} mean {e.mean():+9.4f}  std {e.std():8.4f}  max|e| {np.abs(e).max():8.4f}")
  tracking = log.true_pose[-1000:] - log.reference[-1000:]
  tracking[:, 5] = (tracking[:, 5] + 45.0) % 90.0 - 45.0
  print("truth - reference, last 1000 cycles:")
  for axis, name in enumerate(AXES):
    print(f"  {name:9s} mean {tracking[:, axis].mean():+9.4f}  std {tracking[:, axis].std():8.4f}")
  print(f"final true pose      {np.array2string(log.true_pose[-1], precision=3)}")
  print(f"final reference      {np.array2string(log.reference[-1], precision=3)}")

  print("mlc_cycle in the closed loop:", percentiles_us(log.cycle_ns))
  poses, replay_ns = replay(CONFIG, log.hall, plant.pc_time_to_shutdown_ms)
  print("mlc_cycle on replayed frames:", percentiles_us(replay_ns),
        "(same estimates)" if np.array_equal(poses, log.estimated_pose) else "(ESTIMATES DIFFER)")
  for config in NETWORK_CONFIGS:
    print(f"mlc_network_infer, {config.name}:", percentiles_us(network_ns(config, log.hall[:2000])))

  out = REPOSITORY_ROOT / "outputs" / "simulation" / f"maglevctl_{time.strftime('%Y%m%d_%H%M%S')}.npz"
  out.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(out, **vars(log), replay_ns=replay_ns)
  print(f"log: {out}")


if __name__ == "__main__":
  main()
