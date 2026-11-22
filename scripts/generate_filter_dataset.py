"""Record closed-loop runs for fitting the Kalman noise covariances Q and R offline.

Usage: python scripts/generate_filter_dataset.py [estimator] [seed ...]   (default: neural 0)

Each run saves `data/filter_fit/<estimator>_<scenario>_seed<seed>.npz` with time, reference, true pose, the
raw estimator output, the pose and velocity the loop filter returned, and the config as JSON. The true pose
is for evaluation only. Q and R can be fitted on the estimator output without running the simulator again.
"""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from maglevclosedloop.config import ClosedLoopConfig
from maglevclosedloop.factory import build_closed_loop

OUT = Path(__file__).resolve().parents[1] / "data" / "filter_fit"
HOME = (120.0, 120.0, 4.0, 0.0, 0.0, 0.0)


def schedule(*steps: tuple[float, dict[int, float]]):
  """Piecewise constant reference: each step is (start time in s, {axis: offset from HOME})."""
  rows = [(0.0, HOME)]
  for start, offsets in steps:
    pose = list(HOME)
    for axis, value in offsets.items():
      pose[axis] += value
    rows.append((start, tuple(pose)))
  return tuple(rows)


# duration in s, schedule. Axes: 0 x, 1 y, 2 z (mm), 3 roll, 4 pitch, 5 yaw (deg)
SCENARIOS = {
  "hover": (0.2, schedule()),
  "xy_small": (0.4, schedule((0.05, {0: 1.0}), (0.15, {0: 1.0, 1: 1.0}), (0.25, {1: -1.0}), (0.35, {}))),
  "xy_large": (0.4, schedule((0.05, {0: 5.0}), (0.2, {0: 5.0, 1: -5.0}), (0.35, {}))),
  "z_tilt": (0.4, schedule((0.05, {2: 1.0}), (0.15, {2: 1.0, 3: 1.0}), (0.25, {4: -1.0}), (0.35, {}))),
  "yaw_mixed": (0.4, schedule((0.05, {5: 3.0}), (0.15, {5: 3.0, 0: 2.0, 1: 2.0}), (0.25, {5: -3.0, 2: -1.0}), (0.35, {}))),
}


def main(estimator: str = "neural", *seeds: str) -> None:
  OUT.mkdir(parents=True, exist_ok=True)
  for seed in map(int, seeds or ("0",)):
    for name, (duration_s, reference) in SCENARIOS.items():
      config = ClosedLoopConfig(estimator=estimator, reference_schedule=reference, duration_s=duration_s, seed=seed)
      loop = build_closed_loop(config)
      log = loop.run(round(duration_s / config.plant().dt), config.initial_pose_mmdeg)
      path = OUT / f"{estimator}_{name}_seed{seed}.npz"
      np.savez_compressed(
        path,
        time_s=log.time_s.numpy(), reference=log.reference.numpy(), true_pose=log.measured_pose.numpy(),
        estimated_pose=log.estimated_pose.numpy(), filtered_pose=log.filtered_pose.numpy(), velocity=log.velocity.numpy(),
        wrench=log.wrench.numpy(), dt_s=config.plant().dt, config=json.dumps(dataclasses.asdict(config), default=str),
      )
      print("saved", path.name, flush=True)


if __name__ == "__main__":
  main(*sys.argv[1:])
