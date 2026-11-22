"""Closed-loop check of Q candidates from `fit_filter_noise.py`: same scenarios, same seed, only Q differs.

Usage: python scripts/compare_filter_q.py [estimator] [seed]   (default: neural 2)

Q candidates are read from `data/filter_fit/fit_<estimator>.json`, plus the bandwidth rule of the repository.
Reports the RMS tracking error against the reference and the peak coil command (limit: `coil_limit_incr`).
"""

import dataclasses
import json
import sys
from pathlib import Path

import torch
from generate_filter_dataset import SCENARIOS

from maglevclosedloop.config import ClosedLoopConfig
from maglevclosedloop.factory import build_closed_loop
from maglevclosedloop.native import LinearKalmanFilter

DATA = Path(__file__).resolve().parents[1] / "data" / "filter_fit"
RUN = ("xy_large", "yaw_mixed")


def main(estimator: str = "neural", seed: str = "2") -> None:
  fits = json.loads((DATA / f"fit_{estimator}.json").read_text())
  r_std = fits.pop("measurement_std_hover_m_rad")
  candidates = {"bandwidth rule (factor 5)": None, **{k: v for k, v in fits.items() if "(p only)" not in k and "(open)" not in k}}
  for scenario in RUN:
    duration_s, reference = SCENARIOS[scenario]
    config = ClosedLoopConfig(estimator=estimator, reference_schedule=reference, duration_s=duration_s, seed=int(seed))
    loop = build_closed_loop(config)
    plant = config.plant()
    kalman = config.neural.kalman if estimator == "neural" else config.gauss_newton.kalman
    print(f"scenario {scenario}: tracking RMS (mm, deg) per axis | velocity-command peak | max coil command (limit {plant.coil_limit_incr:.0f})")
    for name, q in candidates.items():
      if q is not None:
        loop.motion_filter = LinearKalmanFilter(
          dataclasses.replace(kalman, bandwidth_factor=None, process_psd=tuple(q), measurement_std=tuple(r_std)), plant.dt
        )
      torch.manual_seed(config.seed)
      log = loop.run(round(duration_s / plant.dt), config.initial_pose_mmdeg)
      rms = (log.measured_pose - log.reference)[200:].square().mean(0).sqrt()
      est = (log.filtered_pose - log.measured_pose)[200:].square().mean(0).sqrt()
      peak = log.command[..., :2].norm(dim=-1).max().item()
      print(f"  {name:32s} track", " ".join(f"{v:7.4f}" for v in rms.tolist()), "| filt. err", " ".join(f"{v:7.4f}" for v in est.tolist()), f"| peak {peak:8.0f}", flush=True)


if __name__ == "__main__":
  main(*sys.argv[1:3])
