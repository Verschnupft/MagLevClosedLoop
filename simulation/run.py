"""Closed loop: MagLevSim + libmaglevctl. Edit the values below, then in `simulation/` (WSL):
`python run.py [estimator ...]` (default: all of ESTIMATORS).

Per estimator: per-axis estimation error against ground truth and tracking error while hovering, and the cycle times
of `mlc_cycle` in the closed loop and on the replayed Hall frames (networks also with ONNX Runtime on the CPU). Logs and
a summary go to `outputs/simulation/`.
"""

import json
import sys
import time

import numpy as np
import torch
from maglevsim import MagLevSim, ZeroController
from maglevsim.config import GridConfig, SimConfig

from maglevctlsim.loop import REPOSITORY_ROOT, network_ns, pose_error, replay, run, sim_overrides

THESIS_CONFIGS = REPOSITORY_ROOT / "maglevctl" / "configs" / "thesis"  # <name>.ini, networks also <name>_cpu.ini
ESTIMATORS = (
  "template",  # maglevctl/configs/apm4330.ini: the template's Gauss-Newton fit with its EMA filter
  "log_mlp", "log_gnn", "log_cnn", "log_transformer_s",
  "kf_log_mlp", "kf_log_gnn", "kf_log_cnn", "kf_log_transformer_s",
)
GRID_ROWS, GRID_COLS = 1, 1  # the configs' [tiles] must match
INITIAL_POSE_MMDEG = (124.0, 117.0, 0.0, 0.0, 0.0, 4.0)  # lying, a few mm / deg off the tile centre
CYCLES = 12000  # rest 500 + settle 4000 cycles, then lift-off to 4 mm at 1 um per cycle (maglevctl.cpp)
HOVER_CYCLES = 3000  # the last cycles: the mover hovers at 4 mm (lift-off ends at about cycle 8500)
SENSOR_NOISE_STD_COUNTS = 4.0
CURRENT_DYNAMICS = False  # MagLevSim: drive delay and current / eddy-current lag
# Coil field in the simulated Hall data: off (then the controller runs without compensation, loop.sim_overrides); the
# template's compensation is identified on the hardware and does not match the simulator's coil field model.
COIL_FIELD_IN_HALL = False
NETWORK_CONFIGS = tuple(sorted((REPOSITORY_ROOT / "simulation" / "configs").glob("*.ini")))  # start networks, timed
SIM_DEVICE = None  # None: CUDA when available
SEED = 0
AXES = ("x_mm", "y_mm", "z_mm", "roll_deg", "pitch_deg", "yaw_deg")


def config_path(name: str):
  return REPOSITORY_ROOT / "maglevctl" / "configs" / "apm4330.ini" if name == "template" else THESIS_CONFIGS / f"{name}.ini"


def times_us(ns: np.ndarray) -> dict:
  us = ns / 1000.0
  return {"median": float(np.median(us)), "p99": float(np.percentile(us, 99)), "max": float(us.max())}


def text(t: dict) -> str:
  return f"median {t['median']:7.1f}  p99 {t['p99']:7.1f}  max {t['max']:7.1f} us"


def evaluate(sim: MagLevSim, name: str, stamp: str) -> dict:
  config = config_path(name)
  torch.manual_seed(SEED)
  start = time.perf_counter()
  log = run(sim, config, CYCLES, INITIAL_POSE_MMDEG)
  print(f"\n=== {name}: {CYCLES} cycles in {time.perf_counter() - start:.0f} s ({sim.device})")
  hover = slice(-HOVER_CYCLES, None)
  error = pose_error(log)[hover]
  tracking = log.true_pose[hover] - log.reference[hover]
  tracking[:, 5] = (tracking[:, 5] + 45.0) % 90.0 - 45.0
  print(f"hover, last {HOVER_CYCLES} cycles:  estimate - truth (mean, std)  |  truth - reference (mean, std)")
  for axis, axis_name in enumerate(AXES):
    e, t = error[:, axis], tracking[:, axis]
    print(f"  {axis_name:9s} {e.mean():+9.4f} {e.std():8.4f}  |  {t.mean():+9.4f} {t.std():8.4f}")
  row = {
    "estimator": name,
    "estimate_mean": error.mean(0).tolist(), "estimate_std": error.std(0).tolist(),
    "tracking_mean": tracking.mean(0).tolist(), "tracking_std": tracking.std(0).tolist(),
    "final_true_pose": log.true_pose[-1].tolist(),
    "closed_loop_us": times_us(log.cycle_ns),
  }
  print("mlc_cycle in the closed loop:        ", text(row["closed_loop_us"]))
  poses, replay_ns = replay(config, log.hall, sim.config.pc_time_to_shutdown_ms, sim_overrides(sim))
  row["replay_us"] = times_us(replay_ns)
  row["replay_same_estimates"] = bool(np.array_equal(poses, log.estimated_pose))
  print("mlc_cycle on replayed frames:        ", text(row["replay_us"]),
        "(same estimates)" if row["replay_same_estimates"] else "(ESTIMATES DIFFER)")
  cpu = THESIS_CONFIGS / f"{name}_cpu.ini"
  if cpu.exists():
    _, cpu_ns = replay(cpu, log.hall, sim.config.pc_time_to_shutdown_ms, sim_overrides(sim))
    row["replay_cpu_us"] = times_us(cpu_ns)
    print("mlc_cycle replayed, ONNX Runtime CPU:", text(row["replay_cpu_us"]))
  np.savez_compressed(REPOSITORY_ROOT / "outputs" / "simulation" / f"{stamp}_{name}.npz", **vars(log),
                      replay_ns=replay_ns)
  return row


def main() -> None:
  names = sys.argv[1:] or ESTIMATORS
  plant = SimConfig(
    grid=GridConfig(rows=GRID_ROWS, cols=GRID_COLS),
    sensor_noise_std=SENSOR_NOISE_STD_COUNTS,
    enable_current_dynamics=CURRENT_DYNAMICS,
    scaling_const_stator=SimConfig.scaling_const_stator if COIL_FIELD_IN_HALL else 0.0,
    device=SIM_DEVICE,
  )
  sim = MagLevSim(config=plant, controller=ZeroController())
  stamp = time.strftime("%Y%m%d_%H%M%S")
  (REPOSITORY_ROOT / "outputs" / "simulation").mkdir(parents=True, exist_ok=True)
  rows = [evaluate(sim, name, stamp) for name in names]
  if "template" in names:
    hall = np.load(REPOSITORY_ROOT / "outputs" / "simulation" / f"{stamp}_template.npz")["hall"][:2000]
    for config in NETWORK_CONFIGS:
      print(f"mlc_network_infer, {config.name}:", text(times_us(network_ns(config, hall))))
  summary = REPOSITORY_ROOT / "outputs" / "simulation" / f"{stamp}_summary.json"
  summary.write_text(json.dumps(rows, indent=1))
  print(f"\nsummary: {summary}")


if __name__ == "__main__":
  main()
