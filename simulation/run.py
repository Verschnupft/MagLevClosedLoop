"""Closed loop: MagLevSim + libmaglevctl. Edit the values below, then in `simulation/` (WSL):
`python run.py [--program FILE] [--controller imc] [--feedforward] [estimator ...]` (default: all of ESTIMATORS).

Without --program: lift-off and hover (the template's sequence); per estimator the per-axis estimation error against
ground truth and the tracking error while hovering, and the cycle times of `mlc_cycle` in the closed loop and on the
replayed Hall frames (networks also with ONNX Runtime on the CPU). With --program: the trajectory planner
(trajectory/, program file e.g. trajectory/programs/) gives the reference ([sequence] name = external), errors over
the whole controlled part. Logs and a summary go to `outputs/simulation/`.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from maglevsim import MagLevSim, ZeroController
from maglevsim.config import GridConfig, SimConfig

from maglevctlsim.loop import REPOSITORY_ROOT, mlctraj, pose_error, replay, run, sim_overrides

THESIS_CONFIGS = REPOSITORY_ROOT / "maglevctl" / "configs" / "thesis"  # <name>.ini, networks also <name>_cpu.ini
TRAJECTORY_CONFIG = REPOSITORY_ROOT / "trajectory" / "configs" / "beckhoff_default.ini"  # with --program
ESTIMATORS = (
  "template",  # maglevctl/configs/apm4330.ini: the template's Gauss-Newton fit with its EMA filter
  "gauss_newton", "kf_gauss_newton",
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
PROGRAM_MAX_CYCLES = 400000  # with --program: stop 400 cycles after the program has ended, at the latest here
CONTROL_START_CYCLE = 4700  # rest 500 + settle 4000 + soft start 200: the program starts here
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


def overrides_for(args) -> str:
  text = ""
  if args.program:
    text += "[sequence]\nname = external\n"
  if args.controller:
    text += f"[controller]\nname = {args.controller}\n"
  if args.feedforward:
    text += "[feedforward]\nname = acceleration\n"
  for extra in args.set:
    text += extra.replace("\\n", "\n") + "\n"
  return text


def evaluate(sim: MagLevSim, name: str, stamp: str, args) -> dict:
  config = config_path(name)
  torch.manual_seed(SEED)
  start = time.perf_counter()
  overrides = overrides_for(args)
  if args.program:
    trajectory = mlctraj.Trajectory(TRAJECTORY_CONFIG, overrides=f"[program]\nfile = {args.program.resolve()}\n")
    log = run(sim, config, PROGRAM_MAX_CYCLES, INITIAL_POSE_MMDEG, overrides, trajectory, stop_after_done=400)
    trajectory.close()
    part, label = slice(CONTROL_START_CYCLE, None), f"program {args.program.name}, controlled part"
  else:
    log = run(sim, config, CYCLES, INITIAL_POSE_MMDEG, overrides)
    part, label = slice(-HOVER_CYCLES, None), f"hover, last {HOVER_CYCLES} cycles"
  cycles = len(log.true_pose)
  print(f"\n=== {name}: {cycles} cycles in {time.perf_counter() - start:.0f} s ({sim.device})")
  error = pose_error(log)[part]
  tracking = log.true_pose[part] - log.reference[part]
  tracking[:, 5] = (tracking[:, 5] + 45.0) % 90.0 - 45.0
  print(f"{label}:  estimate - truth (mean, std, max abs)  |  truth - reference (mean, std, max abs)")
  for axis, axis_name in enumerate(AXES):
    e, r = error[:, axis], tracking[:, axis]
    print(f"  {axis_name:9s} {e.mean():+9.4f} {e.std():8.4f} {np.abs(e).max():8.4f}  |"
          f"  {r.mean():+9.4f} {r.std():8.4f} {np.abs(r).max():8.4f}")
  row = {
    "estimator": name, "overrides": overrides, "cycles": cycles,
    "estimate_mean": error.mean(0).tolist(), "estimate_std": error.std(0).tolist(),
    "estimate_max_abs": np.abs(error).max(0).tolist(),
    "tracking_mean": tracking.mean(0).tolist(), "tracking_std": tracking.std(0).tolist(),
    "tracking_max_abs": np.abs(tracking).max(0).tolist(),
    "final_true_pose": log.true_pose[-1].tolist(),
    "closed_loop_us": times_us(log.cycle_ns),
  }
  print("mlc_cycle in the closed loop:        ", text(row["closed_loop_us"]))
  replay_ns = np.zeros(0)
  if not args.program:
    replay_overrides = (sim_overrides(sim) or "") + overrides or None
    poses, replay_ns = replay(config, log.hall, sim.config.pc_time_to_shutdown_ms, replay_overrides)
    row["replay_us"] = times_us(replay_ns)
    row["replay_same_estimates"] = bool(np.array_equal(poses, log.estimated_pose))
    print("mlc_cycle on replayed frames:        ", text(row["replay_us"]),
          "(same estimates)" if row["replay_same_estimates"] else "(ESTIMATES DIFFER)")
    cpu = THESIS_CONFIGS / f"{name}_cpu.ini"
    if cpu.exists():
      _, cpu_ns = replay(cpu, log.hall, sim.config.pc_time_to_shutdown_ms, replay_overrides)
      row["replay_cpu_us"] = times_us(cpu_ns)
      print("mlc_cycle replayed, ONNX Runtime CPU:", text(row["replay_cpu_us"]))
  np.savez_compressed(REPOSITORY_ROOT / "outputs" / "simulation" / f"{stamp}_{name}.npz", **vars(log),
                      replay_ns=replay_ns)
  return row


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("estimators", nargs="*", default=list(ESTIMATORS))
  parser.add_argument("--program", type=Path, help="program file of the trajectory planner")
  parser.add_argument("--controller", choices=("pid", "imc"))
  parser.add_argument("--feedforward", action="store_true", help="[feedforward] name = acceleration")
  parser.add_argument("--set", action="append", default=[], help=r'config text, e.g. "[control]\nlambda_s = ..."')
  parser.add_argument("--tag", default="", help="added to the output file names")
  args = parser.parse_args()
  plant = SimConfig(
    grid=GridConfig(rows=GRID_ROWS, cols=GRID_COLS),
    sensor_noise_std=SENSOR_NOISE_STD_COUNTS,
    enable_current_dynamics=CURRENT_DYNAMICS,
    scaling_const_stator=SimConfig.scaling_const_stator if COIL_FIELD_IN_HALL else 0.0,
    device=SIM_DEVICE,
  )
  sim = MagLevSim(config=plant, controller=ZeroController())
  stamp = time.strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else "")
  (REPOSITORY_ROOT / "outputs" / "simulation").mkdir(parents=True, exist_ok=True)
  rows = [evaluate(sim, name, stamp, args) for name in args.estimators]
  summary = REPOSITORY_ROOT / "outputs" / "simulation" / f"{stamp}_summary.json"
  summary.write_text(json.dumps(rows, indent=1))
  print(f"\nsummary: {summary}")


if __name__ == "__main__":
  main()
