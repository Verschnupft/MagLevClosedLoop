"""Run the pose estimator on the open-loop motion trajectories of MagLevPoseEstimation (read-only input).

Usage: python scripts/generate_open_loop_dataset.py [estimator] [trajectory_count]   (default: neural 4)

Same schema as `generate_filter_dataset.py` (without controller signals), so that Q can be fitted on open-loop
and on closed-loop data in the same way. Hall noise: Gaussian with the closed-loop standard deviation.
The prior of the estimator is the previous true pose, as in the MagLevPoseEstimation rollout.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from maglevclosedloop.config import ClosedLoopConfig
from maglevclosedloop.native import GaussNewtonPoseEstimator, NeuralPoseEstimator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "filter_fit"
SOURCE = ROOT.parent / "MagLevPoseEstimation" / "data" / "filter_tuning_seed20261029" / "motion" / "test"


def main(estimator_name: str = "neural", count: str = "4") -> None:
  config = ClosedLoopConfig(estimator=estimator_name)
  plant = config.plant()
  if estimator_name == "neural":
    estimator = NeuralPoseEstimator.from_checkpoint(plant, ROOT / config.neural.checkpoint_path)
  else:
    estimator = GaussNewtonPoseEstimator(plant, config.gauss_newton)
  OUT.mkdir(parents=True, exist_ok=True)
  generator = torch.Generator().manual_seed(0)
  for path in sorted(SOURCE.glob("trajectory_*.npz"))[: int(count)]:
    data = np.load(path)
    poses = torch.from_numpy(data["poses"])
    hall = torch.from_numpy(data["hall"][:, 0]).double()
    hall = hall + config.sensor_noise_std_counts * torch.randn(hall.shape, generator=generator, dtype=torch.float64)
    estimates = [poses[0]]
    for k in range(1, len(poses)):
      prior = poses[k - 1]  # previous true pose
      estimates.append(estimator.estimate(hall[k][None], prior, prior).double())
    estimates = torch.stack(estimates)
    # the closed loop stays near yaw 0; compare on the 90-degree yaw branch of the truth
    estimates[:, 5] += 90.0 * torch.round((poses[:, 5] - estimates[:, 5]) / 90.0)
    name = f"{estimator_name}_openloop_{path.stem}"
    np.savez_compressed(
      OUT / f"{name}.npz",
      time_s=data["times_s"], true_pose=poses.numpy(), estimated_pose=estimates.numpy(),
      dt_s=1.0 / int(data["sample_rate_hz"]), config=json.dumps({"source": str(path.name), "estimator": estimator_name}),
    )
    err = (estimates - poses)[200:].std(0)
    print("saved", name, "est. error std", [round(float(v), 4) for v in err], flush=True)


if __name__ == "__main__":
  main(*sys.argv[1:3])
